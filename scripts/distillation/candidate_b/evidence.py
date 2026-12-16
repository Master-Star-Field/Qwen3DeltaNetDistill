"""Second one-way exclusion pass against prior validation and BM25 evidence.

Scan a 16-word window at EVERY position in reference material. Query the
candidate side at stride 16. Thus every contiguous match of >=31 normalized
words is covered, irrespective of alignment. This check is an addition to
the exact, numeric-template, 13-gram, schema and embedding gates.
"""

import argparse
import hashlib
import json
import os
import re
from array import array
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from guard import canon, hashes
from records import DEFAULT, STRATA, ids_of, lines, renderer

from occ_distill.candidate_b.artifacts import atomic
from occ_distill.candidate_b.protocol import read, sha


def fields(text):
    """Separate content spans. Keep tool descriptions, never compare the renderer itself."""
    if "<tools>" in text and "</tools>" in text:
        before, body = text.split("<tools>", 1)
        raw, after = body.split("</tools>", 1)
        for line in raw.splitlines():
            if not line.strip():
                continue
            try:
                tool = json.loads(line)
            except json.JSONDecodeError:
                yield line
                continue
            stack = [tool]
            while stack:
                item = stack.pop()
                if isinstance(item, dict):
                    stack.extend(item.values())
                elif isinstance(item, list):
                    stack.extend(item)
                elif isinstance(item, str):
                    yield item
        # The OCC renderer injects an example function and instructions here.
        before = before.split("# Tools\n\nYou have access to the following functions:")[0]
        if "</IMPORTANT>" in after:
            after = after.split("</IMPORTANT>", 1)[1]
        text = before + "\n" + after
    for part in re.split(
        r"<\|im_(?:start|end)\|>(?:assistant|user|system)?|</?(?:think|tool_response|tool_call)>",
        text,
    ):
        if part.strip():
            yield part.strip()


def prior(root, tok):
    folder = root.parent / "data-audit-v2"
    meta = {}

    def rows(name):
        p = folder / name
        meta[name] = sha(p)
        return lines(p)

    pools = defaultdict(list)
    for r in rows("guarded-disjoint/train.jsonl"):
        if any(r["assistant"]) and r["assistant"].index(True) >= 16 and len(r["ids"]) <= 8192:
            pools[r["recovery_domain"]].append(r)
    for bucket in pools.values():
        bucket.sort(
            key=lambda r: hashlib.sha256(f"8130/{r['record_id']}".encode()).digest(), reverse=True
        )
    cal = []
    while len(cal) < 160:
        n = len(cal)
        for domain in sorted(pools):
            if pools[domain] and len(cal) < 160:
                cal.append(pools[domain].pop())
        if len(cal) == n:
            raise ValueError("missing prior calibration items")
    del pools
    dev = list(rows("guarded-disjoint/validation.jsonl"))
    if len(dev) != 144:
        raise ValueError("bad previous dev")
    prompts = set()
    for r in [*cal, *dev, *rows("guarded/validation.jsonl")]:
        text = tok.decode(r["ids"], skip_special_tokens=False)
        prompts.update(fields(text))
    for src in ("policy-tasks.jsonl", "policy_dev-tasks.jsonl"):
        prompts.update(r["prompt"] for r in rows(src))
    return prompts, meta


def sparse(words):
    for start in range(0, len(words) - 15, 16):
        yield hash(" ".join(words[start : start + 16]))


def stream(root, tok, sources):
    for k in STRATA:
        f = root / "stage" / (k + ".jsonl")
        if sha(f) != sources[k]:
            raise ValueError(f"candidate pool changed {k}")
        for row in lines(f):
            text = tok.decode(ids_of(row).tolist(), skip_special_tokens=False)
            yield k, row, text


def prepare_worker(keys, sentinel):
    global _keys
    if hash("candidate-b-reference") != sentinel:
        raise RuntimeError("PYTHONHASHSEED must be fixed when using multiple processes")
    _keys = set(keys)


def shard_hits(job):
    path, signature, bank, directory = job
    if sha(path) != signature:
        raise ValueError(f"corrupt evidence {path.name}")
    target = directory / (signature + ".json")
    archive = pq.ParquetFile(path)
    expected = archive.metadata.num_rows
    if target.exists():
        record = read(target)
        values = record["keys"]
        if (
            record["bank"] == bank
            and record["rows"] == expected
            and record["sha"] == hashlib.sha256(array("q", values)).hexdigest()
            and set(values) <= _keys
        ):
            return expected, values
    hits = set()
    count = 0
    for batch in archive.iter_batches(batch_size=128, columns=["text"]):
        for value in batch.column(0).to_pylist():
            hits.update(_keys.intersection(hashes(canon(value), 16)))
            count += 1
    if count != expected:
        raise ValueError("incomplete evidence shard")
    values = sorted(hits)
    atomic(
        target,
        dict(
            bank=bank, rows=count, keys=values, sha=hashlib.sha256(array("q", values)).hexdigest()
        ),
    )
    return count, values


def collect_hits(needed, jobs, workers):
    # The intermediate hash values stay local. The release records SHA256 IDs only.
    keys = array("q", sorted(needed))
    sentinel = hash("candidate-b-reference")
    bank = hashlib.sha256(keys).hexdigest()
    items = [(path, sig, bank, dest) for path, sig, dest in jobs]
    if workers == 1:
        prepare_worker(keys, sentinel)
        yield from map(shard_hits, items)
        return
    with ProcessPoolExecutor(
        max_workers=workers, initializer=prepare_worker, initargs=(keys, sentinel)
    ) as pool:
        yield from pool.map(shard_hits, items)


def screen(root, workers=1):
    if workers > 1 and not os.environ.get("PYTHONHASHSEED", "").isdecimal():
        raise ValueError("set a numeric PYTHONHASHSEED for parallel checks")
    tok, _ = renderer()
    prompts, meta = prior(root, tok)
    previous = {canon(s, True) for s in prompts if len(canon(s).split()) >= 4}
    sub = {h for text in prompts for h in hashes(canon(text))}
    sources = {k: sha(root / "stage" / (k + ".jsonl")) for k in STRATA}
    rejected = defaultdict(set)
    needed = set()
    for k, r, text in stream(root, tok, sources):
        if any(canon(v, True) in previous for v in (r["query"], *r["turns"])) or any(
            not sub.isdisjoint(hashes(canon(s))) for s in fields(text)
        ):
            rejected[k].add(r["sha"])
        else:
            needed.update(sparse(canon(text).split()))
    counts = {k: len(rejected[k]) for k in STRATA}
    print("prior exclusions", counts, "sparse keys", len(needed), flush=True)
    assets = read(root / "evaluation/assets.json")["browsecomp-plus-corpus"]["files"]
    hits = set()
    n = 0
    jobs = [
        (root / "bm25" / Path(name).name, entry["sha256"], root / "guard" / "evidence-cache")
        for name, entry in sorted(assets.items())
    ]
    for size, matched in collect_hits(needed, jobs, workers):
        hits.update(matched)
        n += size
        print("evidence documents", n, "matching keys", len(hits), flush=True)
    if n != 100195:
        raise ValueError("incomplete search evidence")
    if hits:
        for k, row, text in stream(root, tok, sources):
            if not hits.isdisjoint(sparse(canon(text).split())):
                rejected[k].add(row["sha"])
    atomic(
        root / "guard/evidence-v2.json",
        dict(
            sources=sources,
            prior=meta,
            previous=counts,
            archive=sha(root / "evaluation/assets.json"),
            documents=n,
            drop={k: sorted(rejected[k]) for k in STRATA},
        ),
    )
    print("total additional exclusions", sum(len(v) for v in rejected.values()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    args = p.parse_args()
    screen(args.root, args.workers)
