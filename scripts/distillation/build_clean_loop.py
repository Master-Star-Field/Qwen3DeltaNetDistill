"""Select whole independent conversations for the shared-loop recovery pilot."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from occ_distill.data.holdout_guard import (
    VERSION,
    digest,
    identity_keys,
    normalize,
    validate_rows,
)
from occ_distill.data.recovery_tasks import build, build_long_recovery
from occ_distill.runtime.io import atomic_json, sha256

# Predeclared, independent of evaluations or predictions.
BUDGET = {
    "train": {
        "replay_0": 64,
        "replay_1": 24,
        "replay_2": 24,
        "replay_3": 96,
        "math": 24,
        "retrieval": 8,
        "variable_tracking": 8,
        "frequency": 8,
    },
    "validation": {
        "replay_0": 8,
        "replay_1": 4,
        "replay_2": 4,
        "replay_3": 8,
        "math": 4,
        "retrieval": 2,
        "variable_tracking": 2,
        "frequency": 2,
    },
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_rows(folder, relative, lexical, semantic):
    path = folder / relative
    if sha256(path) != lexical["source_sha256"][relative]:
        raise ValueError(f"Audit is stale for {relative}")
    audit = [r["files"][relative] for r in (lexical, semantic)]
    flagged = set(audit[0]["flags"]) | set(audit[1]["flags"])
    count = 0
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            count += 1
            if row["record_id"] not in flagged:
                yield row
    if any(entry["records"] != count for entry in audit):
        raise ValueError("Incomplete coverage of training candidates")


def user_keys(tokenizer, row):
    text = tokenizer.decode(row["ids"], skip_special_tokens=False)
    messages = [p.split("<|im_end|>")[0] for p in text.split("<|im_start|>user\n")[1:]]
    return {digest(words) for s in messages if len(words := normalize(s, template=True)) >= 8}


def make(folder, output):
    reports = [read(folder / f"{mode}.json") for mode in ("lexical", "semantic")]
    lexical, semantic = reports
    for report, mode in zip(reports, ("lexical", "semantic"), strict=True):
        if report["version"] != VERSION or report["mode"] != mode:
            raise ValueError("Unexpected corpus audit")
    for field in ("source_sha256", "reference_fingerprint", "holdout"):
        if lexical[field] != semantic[field]:
            raise ValueError("Mismatched corpus audits")
    if semantic["threshold"] > 0.80:
        raise ValueError("Semantic filtering is too permissive")
    source_hashes = lexical["source_sha256"]
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    if sha256(folder / "tokenizer.json") != source_hashes["tokenizer.json"]:
        raise ValueError("Tokenizer changed")
    output.mkdir()
    manifest = {
        "version": VERSION,
        "tokenizer_sha256": source_hashes["tokenizer.json"],
        "holdout": lexical["holdout"],
        "audit_sha256": {s: sha256(folder / f"{s}.json") for s in ("lexical", "semantic")},
        "semantic_threshold": semantic["threshold"],
        "semantic_model_sha256": semantic["model_sha256"],
        "sampling_seed": 1729,
        "source_sha256": {},
        "synthetic_seed": 2926,
        "gsm8k_rows": 0,
        "splits": {},
    }
    rng = random.Random(manifest["sampling_seed"])
    seen = set()
    for line in (folder / "base/test.jsonl").read_text(encoding="utf-8").splitlines():
        seen.update(identity_keys(json.loads(line)))
    other_prompts = set()
    for split in ("validation", "train"):
        limit = 128 if split == "train" else 24
        tasks = list(build(split, limit, 512, manifest["synthetic_seed"]))
        tasks.extend(build_long_recovery(split, limit // 2, 512, manifest["synthetic_seed"]))
        synthetic = {row["id"]: row for row in tasks}
        pool = defaultdict(list)
        for source in ("base", "recovery-v2-data"):
            relative = f"{source}/{split}.jsonl"
            manifest["source_sha256"][relative] = source_hashes[relative]
            for row in source_rows(folder, relative, *reports):
                if source == "base":
                    if not 64 <= len(row["ids"]) <= 4096:
                        continue
                    row["recovery_domain"] = "replay_" + str(row["component"])
                else:
                    # No GSM8K rows or uncontrolled replays. Check both ID and actual contents.
                    task = synthetic.get(row["record_id"])
                    if task is None:
                        continue
                    text = tokenizer.decode(row["ids"], skip_special_tokens=False)
                    if (
                        task["kind"] != row["recovery_domain"]
                        or task["prompt"] not in text
                        or task["solution"] not in text
                    ):
                        raise ValueError("Mismatch between generator and synthetic example")
                pool[row["recovery_domain"]].append(row)
        selected = []
        current_prompts = set()
        for domain, n in BUDGET[split].items():
            candidates = pool[domain]
            rng.shuffle(candidates)
            used = 0
            for row in candidates:
                keys = identity_keys(row)
                prompts = user_keys(tokenizer, row)
                if seen.intersection(keys) or other_prompts.intersection(prompts):
                    continue
                seen.update(keys)
                current_prompts.update(prompts)
                selected.append(row)
                used += 1
                if used == n:
                    break
            if used != n:
                raise ValueError(f"Too few distinct {split}/{domain} conversations: {used}/{n}")
        other_prompts.update(current_prompts)
        rng.shuffle(selected)
        path = output / f"{split}.jsonl"
        with path.open("x", encoding="utf-8", newline="\n") as file:
            for row in selected:
                file.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
        manifest["splits"][split] = {
            "sha256": sha256(path),
            "records": len(selected),
            "tokens": sum(len(row["ids"]) for row in selected),
            "domains": dict(Counter(row["recovery_domain"] for row in selected)),
        }
    validate_rows(output, manifest)
    atomic_json(output / "manifest.json", manifest)
    print(json.dumps(manifest["splits"], indent=2))
    print("manifest_sha256", sha256(output / "manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    make(args.root, args.output)
