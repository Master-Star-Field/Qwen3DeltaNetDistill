"""Verify every synthetic label independently, then seal disjoint SFT and policy data."""

import argparse
import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from occ_distill.data.holdout_guard import VERSION, digest, identity_keys, turns, validate_rows
from occ_distill.data.verify_curriculum import solve
from occ_distill.runtime.io import atomic_json, sha256


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_row(tokenizer, row, task):
    text = tokenizer.decode(row["ids"], skip_special_tokens=False)
    prompt, answer = turns(text)
    target = solve(row["recovery_domain"], row["task_family"], prompt)
    field = ", ".join(target) if isinstance(target, list) else target
    if row["record_id"] != digest(prompt) or not answer.endswith("#### " + field):
        raise ValueError(f"Synthetic target mismatch in {row['record_id']}")
    if task and (task["target"] != target or task["prompt"] != prompt):
        raise ValueError("Unverified rollout prompt or label")


def seal(root, output):
    reports = [load(root / f"{mode}.json") for mode in ("lexical", "semantic")]
    for field in ("version", "holdout", "source_sha256", "reference_fingerprint"):
        if reports[0][field] != reports[1][field]:
            raise ValueError("Audit versions differ")
    if reports[0]["version"] != VERSION or reports[1]["threshold"] > 0.8:
        raise ValueError("Unexpected audit configuration")
    hashes = reports[0]["source_sha256"]
    if sha256(root / "tokenizer.json") != hashes["tokenizer.json"]:
        raise ValueError("Changed tokenizer")
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    output.mkdir()
    manifest = {
        "version": VERSION,
        "tokenizer_sha256": hashes["tokenizer.json"],
        "holdout": reports[0]["holdout"],
        "audit_sha256": {m: sha256(root / (m + ".json")) for m in ("lexical", "semantic")},
        "semantic_threshold": reports[1]["threshold"],
        "semantic_model_sha256": reports[1]["model_sha256"],
        "gsm8k_rows": 0,
        "source_sha256": hashes,
        "splits": {},
    }
    seen = set()
    for split in ("validation", "policy_dev", "policy", "train"):
        name = f"candidate/{split}.jsonl"
        if sha256(root / name) != hashes[name]:
            raise ValueError("Candidate file changed")
        checks = [r["files"][name] for r in reports]
        flags = set(checks[0]["flags"]) | set(checks[1]["flags"])
        tasks = {}
        if split.startswith("policy"):
            with (root / f"{split}-tasks.jsonl").open(encoding="utf-8") as file:
                tasks = {r["id"]: r for r in map(json.loads, file)}
        target = output / f"{split}.jsonl"
        count = tokens = verified = observed = 0
        domains = Counter()
        with (
            (root / name).open(encoding="utf-8") as stream,
            target.open("x", encoding="utf-8", newline="\n") as out,
        ):
            for line in stream:
                observed += 1
                row = json.loads(line)
                if row["record_id"] in flags:
                    continue
                keys = identity_keys(row)
                if seen.intersection(keys):
                    raise ValueError("Repeated input across splits")
                seen.update(keys)
                task = tasks[row["record_id"]] if split.startswith("policy") else None
                if "task_family" in row:
                    audit_row(tokenizer, row, task)
                    verified += 1
                elif task:
                    raise ValueError("Policy inputs must be independently verifiable")
                domains[row["recovery_domain"]] += 1
                count += 1
                tokens += len(row["ids"])
                out.write(
                    json.dumps(task, sort_keys=True, ensure_ascii=False) + "\n" if task else line
                )
        if count == 0 or any(r["records"] != observed for r in checks):
            raise ValueError("Incomplete audit")
        manifest["splits"][split] = {
            "sha256": sha256(target),
            "records": count,
            "tokens": tokens,
            "verified": verified,
            "domains": dict(domains),
            "removed": observed - count,
        }
        print(split, manifest["splits"][split], flush=True)
    validate_rows(output, manifest)
    atomic_json(output / "manifest.json", manifest)
    print("manifest_sha256", sha256(output / "manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    options = parser.parse_args()
    seal(options.root, options.output)
