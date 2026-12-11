"""Prepare arithmetic supervision from a pinned, filtered GSM8K training split."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from datasets import load_dataset

from occ_distill.data.prepare import OverlapFilter, normalized
from occ_distill.runtime.io import atomic_json, sha256
from occ_distill.training.verifiable_rewards import final_answer, numeric

DATASET = "openai/gsm8k"
REVISION = "740312add88f781978c0658806c59bc2815b9866"


def family(question):
    return re.sub(r"\d+", "NUMBER", normalized(question))


def prepare(output):
    dataset = load_dataset(DATASET, "main", revision=REVISION)
    test = [row["question"] for row in dataset["test"]]
    heldout = {family(question) for question in test}
    overlap = OverlapFilter([*test, *heldout])
    rows = {"train": [], "validation": []}
    removed = {"overlap": 0, "duplicate": 0, "unverified": 0}
    seen = set()
    for example in dataset["train"]:
        question = example["question"].strip()
        template = family(question)
        if template in heldout or any(
            overlap.matches([{"role": "user", "content": prompt}])
            for prompt in (question, template)
        ):
            removed["overlap"] += 1
            continue
        if template in seen:
            removed["duplicate"] += 1
            continue
        solution = re.sub(r"<<[^>]+>>", "", example["answer"])
        target = final_answer(solution)
        if numeric(target) is None:
            removed["unverified"] += 1
            continue
        seen.add(template)
        key = hashlib.sha256(template.encode()).hexdigest()
        split = "validation" if int(key[:8], 16) % 20 == 0 else "train"
        rows[split].append(
            dict(
                id=key,
                split=split,
                kind="math",
                prompt=question + "\nWrite the final answer on its own line after ####.",
                solution=solution,
                target=target,
            )
        )
    output.mkdir()
    manifest = dict(
        dataset=DATASET,
        revision=REVISION,
        official_test_questions=len(test),
        removed=removed,
        splits={},
    )
    for split, values in rows.items():
        path = output / f"{split}.jsonl"
        with path.open("x", encoding="utf-8") as file:
            for row in sorted(values, key=lambda row: row["id"]):
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest["splits"][split] = {"records": len(values), "sha256": sha256(path)}
    atomic_json(output / "manifest.json", manifest)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    prepare(parser.parse_args().output)
