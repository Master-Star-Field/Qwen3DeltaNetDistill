"""Remove development episodes containing any exact train-side token span.

Use after, never instead of, the independent benchmark and example guard.
The source corpus is left untouched. No evaluation questions are copied.
"""

import json
import shutil
import argparse
from array import array
from pathlib import Path
from collections import Counter

from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.data.holdout_guard import digest, validate_rows

WINDOW = 64


def windows(ids, width=WINDOW):
    if len(ids) < width:
        raise ValueError("An input is shorter than the exact-overlap window")
    words = array("I", ids)
    data = words.tobytes()
    size = words.itemsize
    for start in range(0, (len(ids) - width + 1) * size, size):
        yield data[start : start + width * size]


def separate(train, dev, width=WINDOW):
    """Retain a list only when none of its exact windows occurs in any train row."""
    if type(width) is not int or width < 2 or not dev:
        raise ValueError("Invalid span check")
    pool = {fragment for row in dev for fragment in windows(row["ids"], width)}
    # Bytes are compared in full. There is no acceptance based on a hash alone.
    n = 0
    for row in train:
        n += 1
        pool.difference_update(windows(row["ids"], width))
    if not n:
        raise ValueError("Empty training data")
    return [all(chunk in pool for chunk in windows(row["ids"], width)) for row in dev]


def derive(parent, target, *, expected):
    if parent.resolve() != parent.absolute() or target.resolve() != target.absolute():
        raise ValueError("No redirected data folders")
    parent = parent.resolve()
    target = target.resolve()
    if parent.parent != target.parent or target.exists():
        raise ValueError("Use a fresh sibling of the guarded corpus")
    manifest = parent / "manifest.json"
    if sha256(manifest) != expected:
        raise ValueError("Unexpected original corpus identity")
    source = json.loads(manifest.read_text(encoding="utf-8"))
    validate_rows(parent, source)
    train = parent / "train.jsonl"
    raw = (parent / "validation.jsonl").read_bytes().splitlines(keepends=True)
    records = [json.loads(line) for line in raw]
    with train.open(encoding="utf-8") as f:
        keep = separate((json.loads(line) for line in f), records)
    dev = [r for r, k in zip(records, keep, strict=True) if k]
    if not dev:
        raise ValueError("No held-out data remains")
    target.mkdir()
    shutil.copyfile(train, target / "train.jsonl")
    held = target / "validation.jsonl"
    held.write_bytes(b"".join(line for line, k in zip(raw, keep, strict=True) if k))
    old = source["splits"]["validation"]
    meta = dict(source)
    meta["splits"] = {
        "train": source["splits"]["train"],
        "validation": dict(
            sha256=sha256(held),
            records=len(dev),
            tokens=sum(len(r["ids"]) for r in dev),
            domains=dict(Counter(r["recovery_domain"] for r in dev)),
            verified=sum(int("task_family" in r) for r in dev),
            removed=old["removed"] + len(records) - len(dev),
        ),
    }
    meta["exact_overlap"] = dict(
        parent=expected,
        width=WINDOW,
        retained_sha256=digest([r["record_id"] for r in dev]),
        source_records=len(records),
    )
    validate_rows(target, meta)
    atomic_json(target / "manifest.json", meta)
    print(meta["exact_overlap"], meta["splits"]["validation"], flush=True)
    print("manifest_sha256", sha256(target / "manifest.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", required=True)
    args = parser.parse_args()
    derive(args.source, args.output, expected=args.expected)
