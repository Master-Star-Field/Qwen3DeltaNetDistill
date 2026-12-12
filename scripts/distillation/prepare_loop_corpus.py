"""Assemble a candidate mixture. Every retained row must still pass both holdout scans."""

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from occ_distill.data.holdout_guard import digest, identity_keys
from occ_distill.data.loop_curriculum import LONG_SPECS, encode_chat, example
from occ_distill.runtime.io import atomic_json, sha256

SEED = 73011
QUOTAS = {
    # original OCC replay, math, ordering, repetitions per context bucket and per ledger family
    "train": ((900, 460, 310, 340), 4800, 1200, 12),
    "validation": ((20, 10, 7, 8), 96, 24, 1),
    "policy": ((0, 0, 0, 0), 192, 0, 1),
    "policy_dev": ((0, 0, 0, 0), 32, 0, 1),
}
FAMILIES = {
    "train": tuple(range(12)),
    "validation": (12, 13),
    "policy": tuple(range(12)),
    "policy_dev": (14, 15),
}


def jsonl(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
            file.write("\n")


def replay(root, split, quotas, seen):
    if not sum(quotas):
        return
    name = f"base/{split}.jsonl"
    flagged = set()
    for mode in ("lexical", "semantic"):
        analysis = json.loads((root / (mode + ".json")).read_text(encoding="utf-8"))
        if sha256(root / name) != analysis["source_sha256"][name]:
            raise ValueError(f"Unverified replay source: {name}")
        flagged.update(analysis["files"][name]["flags"])
    rows = list(jsonl(root / name))
    random.Random(SEED).shuffle(rows)
    counts = [0] * len(quotas)
    for row in rows:
        k = row["component"]
        if counts[k] >= quotas[k] or row["record_id"] in flagged:
            continue
        keys = identity_keys(row)
        if seen.intersection(keys) or not 64 <= len(row["ids"]) <= 16384:
            continue
        seen.update(keys)
        row["recovery_domain"] = "replay_" + str(k)
        counts[k] += 1
        yield row
    if tuple(counts) != quotas:
        raise ValueError(f"Replay shortfall in {split}: {counts}")


def synthetic(tokenizer, split, math_count, order_count, repeats, seen):
    for kind, count in (("math", math_count), ("ordering", order_count)):
        emitted = i = 0
        while emitted < count:
            families = FAMILIES[split]
            pos = i if kind != "math" else i // len(families) * 16 + families[i % len(families)]
            task = example(split, kind, pos, SEED)
            i += 1
            key = digest(task["prompt"].split("\n", 1)[1])
            if key in seen:
                continue
            seen.add(key)
            yield task, encode_chat(tokenizer, task)
            emitted += 1
    caps = (1024, 4096, 8192, 16384) if split.startswith("policy") else (4096, 8192, 16384, 32768)
    for family in LONG_SPECS:
        for cap in caps:
            for index in range(repeats):
                rows = (cap - 128) // 16
                for _ in range(6):
                    task = example(split, family, cap * 100 + index, SEED, rows=rows)
                    row = encode_chat(tokenizer, task)
                    length = len(row["ids"])
                    if 0.90 * cap <= length <= cap:
                        break
                    rows = max(24, int((cap * 0.97 - 64) * rows / max(1, length - 64)))
                else:
                    raise ValueError(f"Failed to size context: {split}/{cap}/{family}")
                row["context_budget"] = cap
                yield task, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    s, d = args.source, args.root
    d.mkdir()
    target = d / "candidate"
    target.mkdir()
    file_hashes = {}
    inputs = json.loads((s / "source_sha256.json").read_text(encoding="utf-8"))
    for name in inputs:
        if name == "tokenizer.json" or name.startswith("base/evaluation/"):
            (d / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(s / name, d / name)
            if sha256(d / name) != inputs[name]:
                raise ValueError("Changed tokenizer or held-out material")
            file_hashes[name] = inputs[name]
    shutil.copytree(s / "minilm", d / "minilm")
    tokenizer = Tokenizer.from_file(str(d / "tokenizer.json"))
    seen = set()
    summary = {}
    reserved_ids = set()
    for row in jsonl(s / "base/test.jsonl"):
        reserved_ids.update(identity_keys(row))
    for split in ("validation", "policy_dev", "policy", "train"):
        quotas, math_count, order_count, repeats = QUOTAS[split]
        rows = list(replay(s, split, quotas, reserved_ids))
        policy = []
        print(split, "replay", len(rows), sum(len(r["ids"]) for r in rows), flush=True)
        for task, row in synthetic(tokenizer, split, math_count, order_count, repeats, seen):
            keys = identity_keys(row)
            if reserved_ids.intersection(keys):
                raise ValueError("Cross-split identity collision")
            reserved_ids.update(keys)
            rows.append(row)
            if split.startswith("policy"):
                policy.append(task)
        if policy:
            write_jsonl(d / f"{split}-tasks.jsonl", policy)
        rng = random.Random(SEED)
        rng.shuffle(rows)
        path = target / f"{split}.jsonl"
        write_jsonl(path, rows)
        file_hashes["candidate/" + path.name] = sha256(path)
        summary[split] = {
            "rows": len(rows),
            "tokens": sum(len(r["ids"]) for r in rows),
            "longest": max(len(r["ids"]) for r in rows),
            "domains": dict(Counter(r["recovery_domain"] for r in rows)),
        }
        print(json.dumps({split: summary[split]}), flush=True)
    atomic_json(d / "source_sha256.json", file_hashes)
    atomic_json(d / "budget.json", summary)


if __name__ == "__main__":
    main()
