"""Prepare explicitly budgeted recovery data for recover-network."""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

from transformers import AutoTokenizer

from occ_distill.data.prepare import encode
from occ_distill.data.recovery_tasks import build, build_long_recovery
from occ_distill.runtime.io import atomic_json, sha256


def encode_recovery(tokenizer, tasks, max_tokens):
    for task in tasks:
        messages = [
            {"role": "user", "content": task["prompt"]},
            {"role": "assistant", "content": task["solution"]},
        ]
        ids, mask = encode(tokenizer, {"messages": messages}, max_tokens + 1)
        if len(ids) > max_tokens or not any(mask):
            raise ValueError(f"Recovery example {task['id']} would lose supervision")
        yield {
            "record_id": task["id"],
            "ids": ids,
            "assistant": mask,
            "recovery_domain": task["kind"],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-tokens", required=True, type=int)
    parser.add_argument("--ordered-retrieval", action="store_true")
    parser.add_argument("--math-data", type=Path)
    parser.add_argument("--math-train-count", type=int, default=256)
    parser.add_argument("--math-validation-count", type=int, default=48)
    args = parser.parse_args()
    if args.math_train_count < 1 or args.math_validation_count < 1:
        parser.error("Math counts must be positive")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    args.output.mkdir()
    manifest = {}
    for split, limit, retrieval_rows in (("train", 128, 512), ("validation", 24, 512)):
        tasks = list(build(split, limit, retrieval_rows, 2926))
        if args.ordered_retrieval:
            tasks.extend(build_long_recovery(split, limit // 2, retrieval_rows, 2926))
        math_source = None
        if args.math_data is not None:
            math_source = args.math_data / f"{split}.jsonl"
            math_count = args.math_train_count if split == "train" else args.math_validation_count
            with math_source.open(encoding="utf-8") as file:
                math_rows = [json.loads(line) for line in islice(file, math_count)]
            if len(math_rows) != math_count:
                raise ValueError(f"Too few arithmetic episodes for {split}")
            if any(row["split"] != split or row["kind"] != "math" for row in math_rows):
                raise ValueError(f"Unexpected arithmetic input in {split}")
            tasks.extend(math_rows)
        recovery = list(encode_recovery(tokenizer, tasks, args.max_tokens))
        recovery_tokens = sum(len(row["ids"]) for row in recovery)
        replay_budget = recovery_tokens // 4
        replay_tokens = 0
        source = args.replay / f"{split}.jsonl"
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                count = len(row["ids"])
                if count <= args.max_tokens and replay_tokens + count <= replay_budget:
                    row["recovery_domain"] = "replay"
                    recovery.append(row)
                    replay_tokens += count
        path = args.output / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as stream:
            for row in recovery:
                stream.write(json.dumps(row) + "\n")
        tokens_by_domain = Counter()
        for row in recovery:
            tokens_by_domain[row["recovery_domain"]] += len(row["ids"])
        manifest[split] = {
            "records": len(recovery),
            "records_by_domain": dict(Counter(row["recovery_domain"] for row in recovery)),
            "tokens_by_domain": dict(tokens_by_domain),
            "recovery_tokens": recovery_tokens,
            "replay_tokens": replay_tokens,
            "sha256": sha256(path),
            "source_sha256": sha256(source),
            "math_source_sha256": sha256(math_source) if math_source is not None else None,
        }
    atomic_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
