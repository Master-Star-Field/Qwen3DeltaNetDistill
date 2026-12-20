import re
import json
import hashlib
from collections import Counter, defaultdict

import requests

from transformers import AutoTokenizer
from datasets import load_dataset

from occ_distill.runtime.paths import ROOT, CONFIG_ROOT
from occ_distill.runtime.events import emit, status, atomic_json
from occ_distill.data.decontamination import browsecomp_query

SEED = "mtai2926-20261206-v1"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def normalized(text):
    return " ".join(re.findall(r"\w+", str(text).lower()))


def clean(row):
    messages = []

    for original in row["messages"]:
        message = {key: value for key, value in original.items() if key != "reasoning_content"}
        message["content"] = message.get("content") or ""

        for call in message.get("tool_calls") or []:
            function = call.get("function", call)
            arguments = function.get("arguments", {})

            if isinstance(arguments, str):
                function["arguments"] = json.loads(arguments)

        messages.append(message)

    tools = row.get("tools") or None

    if isinstance(tools, str):
        tools = json.loads(tools)

    return messages, tools


def split_name(family):
    value = int.from_bytes(bytes.fromhex(digest(f"{SEED}|split|{family}"))[:8], "big") % 1000

    return "train" if value < 900 else "validation" if value < 950 else "test"


class OverlapFilter:
    def __init__(self, questions):
        self.short = set()
        self.index = defaultdict(set)
        self.sizes = {}

        for i, question in enumerate(questions):
            text = normalized(question)
            words = text.split()

            if len(words) < 13:
                if len(words) >= 5:
                    self.short.add(text)

                continue

            grams = {" ".join(words[j : j + 13]) for j in range(len(words) - 12)}
            self.sizes[i] = len(grams)

            for gram in grams:
                self.index[gram].add(i)

    def matches(self, messages):
        for message in messages:
            if message["role"] != "user":
                continue

            text = normalized(message.get("content", ""))

            if text in self.short:
                return True

            words = text.split()
            matches = Counter()

            for gram in {" ".join(words[j : j + 13]) for j in range(max(0, len(words) - 12))}:
                matches.update(self.index.get(gram, ()))

            if any(count >= max(1, 0.8 * self.sizes[i]) for i, count in matches.items()):
                return True

        return False


def heldout_questions(lock):
    path = ROOT / "data/heldout-questions.json"

    if path.exists():
        cached = json.loads(path.read_text())
        if isinstance(cached, dict) and cached.get("format_version") == 2:
            return cached["questions"]

    subsets = json.loads((CONFIG_ROOT / "evaluation_subsets.json").read_text())
    questions = []

    def extract(value):
        if isinstance(value, dict):
            if value.get("role") == "user" and isinstance(value.get("content"), str):
                questions.append(value["content"])

            for child in value.values():
                extract(child)
        elif isinstance(value, list):
            for child in value:
                extract(child)

    repo = "ShishirPatil/gorilla"
    revision = lock["github"][repo]["revision"]
    entries = list(subsets["bfcl_v4"]["categories"].values()) + [subsets["bfcl_v4_memory"]]

    for entry in entries:
        url = f"https://raw.githubusercontent.com/{repo}/{revision}/{entry['source_path']}"
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        assert hashlib.sha256(response.content).hexdigest() == entry["source_sha256"]

        try:
            records = response.json()
        except ValueError:
            records = [json.loads(line) for line in response.content.split(b"\n") if line.strip()]

        ids = set(entry.get("test_ids", []) + entry.get("dev_ids", []))

        for row in records:
            if not ids or str(row.get("id")) in ids:
                extract(row)

    repo = "Tevatron/browsecomp-plus"
    dataset = load_dataset(repo, revision=lock["datasets"][repo]["revision"], split="test")
    ids = set(subsets["browsecomp_plus"]["test_ids"] + subsets["browsecomp_plus"]["dev_ids"])
    selected = 0

    for row in dataset:
        identifier = str(row.get("query_id", row.get("id", row.get("question_id"))))

        if identifier in ids:
            questions.append(browsecomp_query(row.get("question", row.get("query"))))
            selected += 1

    if selected != len(ids):
        raise ValueError(
            f"BrowseComp IDs matched {selected}/{len(ids)}, columns={dataset.column_names}"
        )

    tiny = [
        ("tinyAI2_arc", "ARC-Challenge", "test", "question"),
        ("tinyHellaswag", None, "validation", "ctx"),
        ("tinyMMLU", "all", "test", "question"),
        ("tinyTruthfulQA", "multiple_choice", "validation", "question"),
        ("tinyWinogrande", "winogrande_xl", "validation", "sentence"),
        ("tinyGSM8k", "main", "test", "question"),
    ]

    for name, config, split, field in tiny:
        repo = "tinyBenchmarks/" + name
        dataset = load_dataset(
            repo, config, revision=lock["datasets"][repo]["revision"], split=split
        )
        questions.extend(row[field] for row in dataset)

    questions = [question for question in questions if question]
    atomic_json(path, {"format_version": 2, "questions": questions})

    return questions


def encode(tokenizer, row, cap):
    messages, tools = clean(row)
    text = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    encoded = tokenizer(
        text, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=cap
    )
    spans = [
        (match.start(1), match.end())
        for match in re.finditer(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", text, re.S)
    ]
    mask = [
        int(any(start <= left < end for start, end in spans))
        for left, right in encoded["offset_mapping"]
    ]

    return encoded["input_ids"], mask


def take_quota(rows, quota, namespace):
    selected, remaining = [], quota

    for row in sorted(rows, key=lambda item: digest(f"{SEED}|{namespace}|{item['record_id']}")):
        count = min(len(row["ids"]), remaining)

        if count <= 0:
            break

        selected.append({**row, "ids": row["ids"][:count], "assistant": row["assistant"][:count]})
        remaining -= count

    if remaining:
        raise ValueError(f"Insufficient tokens for {namespace}: short by {remaining}")

    return selected


def prepare():
    status(
        "Preparing training data",
        message="Formatting pinned sources and excluding held-out benchmark overlap",
    )
    protocol = json.loads((CONFIG_ROOT / "training.json").read_text())
    lock = json.loads((CONFIG_ROOT / "sources.lock.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained((ROOT / "runs/model-path.txt").read_text().strip())
    overlap = OverlapFilter(heldout_questions(lock))
    totals = Counter()
    seen = set()
    output = defaultdict(list)

    calibration_tokens = protocol["placement_plan"]["architecture"][
        "initialization_calibration_tokens"
    ]
    for component, item in enumerate(protocol["training"]["mixture"]):
        name = f"{item['dataset'].split('/')[-1]}--{item['split']}"
        path = ROOT / "data/raw" / f"{name}.jsonl"
        revision = lock["datasets"][item["dataset"]]["revision"]
        candidates = defaultdict(list)

        with path.open("rb") as stream:
            row_number = 0

            while True:
                offset = stream.tell()
                line = stream.readline()

                if not line:
                    break

                row_number += 1

                try:
                    row = json.loads(line)
                    messages, tools = clean(row)
                    content_hash = digest(
                        json.dumps([messages, tools], sort_keys=True, ensure_ascii=False)
                    )

                    if content_hash in seen:
                        totals["duplicate"] += 1
                        continue

                    seen.add(content_hash)

                    if overlap.matches(messages):
                        totals["benchmark_overlap"] += 1
                        continue

                    first_user = next(
                        message["content"] for message in messages if message["role"] == "user"
                    )
                    metadata = row.get("metadata") or {}
                    explicit = next(
                        (
                            metadata[key]
                            for key in ["template_id", "task_id", "scenario_id", "original_id"]
                            if metadata.get(key)
                        ),
                        None,
                    )
                    family = (
                        str(explicit) if explicit is not None else digest(normalized(first_user))
                    )
                    record_id = str(row.get("uuid", row.get("id", row_number)))
                    order = digest(f"{SEED}|order|{revision}|{record_id}")
                    candidates[split_name(family)].append(
                        (order, offset, record_id, family, content_hash)
                    )
                except (ValueError, KeyError, TypeError, StopIteration):
                    totals["invalid_record"] += 1

        emit(
            "data_index",
            component=name,
            partitions={key: len(value) for key, value in candidates.items()},
        )

        for split, key in [
            ("train", "training_token_quota"),
            ("validation", "validation_token_quota"),
            ("test", "test_token_quota"),
        ]:
            remaining = item[key]
            iterator = iter(sorted(candidates[split]))

            with path.open("rb") as stream:
                for cap, fraction in zip(
                    [2048, 4096, 8192, 16384], [0.25, 0.4, 0.25, 0.1], strict=False
                ):
                    bucket_remaining = int(item[key] * fraction)

                    while bucket_remaining:
                        try:
                            order, offset, record_id, family, content_hash = next(iterator)
                        except StopIteration:
                            raise ValueError(
                                f"Candidate pool exhausted for {name}/{split}"
                            ) from None

                        stream.seek(offset)
                        row = json.loads(stream.readline())

                        try:
                            ids, mask = encode(tokenizer, row, min(cap, bucket_remaining))
                        except (ValueError, TypeError, KeyError):
                            totals["format_error"] += 1
                            continue

                        if len(ids) < 2:
                            raise ValueError(
                                "A quota produced a conversation shorter than two tokens"
                            )

                        result = {
                            "record_id": record_id,
                            "family": family,
                            "content_hash": content_hash,
                            "component": component,
                            "source_row_offset": offset,
                            "ids": ids,
                            "assistant": mask,
                            "cap": cap,
                        }
                        output[split].append(result)
                        bucket_remaining -= len(ids)
                        remaining -= len(ids)

            assert remaining == 0

        train = [row for row in output["train"] if row["component"] == component]
        if calibration_tokens:
            output["calibration"].extend(
                take_quota(train, round(calibration_tokens * item["weight"]), "calibration")
            )
        output["prediction"].extend(
            take_quota(train, item["prediction_matching_token_quota"], "prediction_subset")
        )
        emit(
            "data_component_complete",
            component=name,
            training_tokens=sum(len(row["ids"]) for row in train),
        )

    split_families = {
        key: {row["family"] for row in output[key]} for key in ["train", "validation", "test"]
    }
    assert not (split_families["train"] & split_families["validation"])
    assert not (split_families["train"] & split_families["test"])
    assert not (split_families["validation"] & split_families["test"])
    manifest = {
        "seed": SEED,
        "pad_id": tokenizer.pad_token_id,
        "filters": dict(totals),
        "overlap_filter_version": 2,
        "splits": {},
    }

    for name, rows in output.items():
        path = ROOT / "data" / f"{name}.jsonl"

        with path.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")

        manifest["splits"][name] = {
            "records": len(rows),
            "tokens": sum(len(row["ids"]) for row in rows),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "component_tokens": dict(
                Counter(
                    {
                        i: sum(len(row["ids"]) for row in rows if row["component"] == i)
                        for i in range(4)
                    }
                )
            ),
        }

    atomic_json(ROOT / "data/manifest.json", manifest)
    (ROOT / "runs/prepare.complete").touch()
    status(
        "Data ready",
        message="8M training tokens, 128K validation tokens and 128K held-out tokens materialized",
    )


def load_records(name):
    with (ROOT / "data" / f"{name}.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


if __name__ == "__main__":
    prepare()
