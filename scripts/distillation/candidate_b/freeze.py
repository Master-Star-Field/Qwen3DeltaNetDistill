"""Build immutable CPU-only training packs from screened whole examples.

An update is a list of independent sequences. Capacity never means that text
can flow from one example to the next. No data files belong in Git.
"""

import argparse
import base64
import hashlib
import json
import random
import shutil
import tempfile
from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from guard import LEXICAL_VERSION, MODEL_SHA, QUESTION_SET_SHA, THRESHOLD, canon
from records import DEFAULT, STRATA, TOK_SHA, TPL_SHA, digest, ids_of, one, renderer

from occ_distill.candidate_b.protocol import ROUTER_SPLITS, config, fingerprint, read, sha


@dataclass(slots=True)
class Row:
    src: str
    pos: int
    n: int
    target: int
    ids: tuple[str, ...]


def load(root, preview):
    info = read(root / "guard/refs.json") if not preview else {}
    if not preview and (
        info["digest"] != QUESTION_SET_SHA
        or info["model"] != MODEL_SHA
        or info["threshold"] != THRESHOLD
        or sha(root / "guard/protected.npy") != info["embeddings"]
    ):
        raise ValueError("invalid protection metadata")
    extras = {} if preview else read(root / "guard/evidence-v2.json")
    if not preview and (
        extras["documents"] != 100195 or extras["archive"] != sha(root / "evaluation/assets.json")
    ):
        raise ValueError("missing evidence guard")
    provenance = {}
    pools = {}
    seen = set()
    for k in STRATA:
        src = root / "stage" / (k + ".jsonl")
        full = sha(src)
        if read(src.with_suffix(".stats.json"))["sha256"] != full:
            raise ValueError("changed staged source data")
        if not preview and extras["sources"][k] != full:
            raise ValueError("stale supplemental guard")
        exclude = set() if preview else set(extras["drop"][k])
        provenance[k] = {"source": full}
        for mode in ("lex",) if preview else ("lex", "sem"):
            f = root / "guard" / f"{k}.{mode}.json"
            gate = read(f)
            if (
                full != gate["source"]
                or (mode == "lex" and gate.get("version") != LEXICAL_VERSION)
                or (not preview and info["digest"] != gate["refs"])
                or (
                    mode == "sem"
                    and (gate["threshold"] != THRESHOLD or gate["embeddings"] != info["embeddings"])
                )
            ):
                raise ValueError(f"stale guard {f}")
            provenance[k][mode] = sha(f)
            exclude.update(gate["drop"])
        pool = []
        with src.open("rb") as fh:
            while True:
                pos = fh.tell()
                raw = fh.readline()
                if not raw:
                    break
                r = json.loads(raw)
                if r["src"] != k:
                    raise ValueError(f"incorrect source {k}")
                sig = r["sha"]
                if sig in exclude or sig in seen:
                    continue
                seen.add(sig)
                # Cross-fold exclusion by exact text, numeric template, origin
                # and API/document identifiers. Internal duplicates are allowed
                # only for different complete token sequences.
                ids = (
                    digest("skeleton:" + canon(r["query"], True)),
                    r["group"],
                    sig,
                    digest("row:" + k + ":" + r["uid"]),
                    *r["anchors"],
                )
                pool.append(Row(k, pos, r["n"], r.get("extra", {}).get("target", 0), ids))
        pools[k] = pool
        provenance[k].update(accepted=len(pool), rejected=len(exclude))
    return pools, {
        "evidence": None if preview else sha(root / "guard/evidence-v2.json"),
        "filters": provenance,
        "reference": info,
        "tokenizer": TOK_SHA,
        "template": TPL_SHA,
    }


# Each reserved example is an independent request. Avoid spending an entire
# shared toolkit or a broad school subject on a single held-out prompt.
RESERVE = {
    "tool": {"ace": 3, "tool": 1, "repeat": 2, "contrast": 2},
    "math": {"graph": 3, "dm": 1, "nm4": 3, "fm": 1},
    "know": {"sci": 1, "fw": 1},
    "fact": {"fever": 1, "cosmo": 1},
    "search": {"mq": 1, "search": 1},
    "format": {"chat": 2, "turn": 1, "length": 1},
    "long": {"history": 3, "memory": 3, "cite": 4},
}


def reserve(pools, c, rng):
    assigned = {}
    held = {split: [] for split in ROUTER_SPLITS}
    for dom, sources in RESERVE.items():
        for k, r in sources.items():
            candidates = list(pools[k])
            rng.shuffle(candidates)
            freq = Counter(i for row in candidates for i in row.ids)
            if k in ("repeat", "contrast", "history", "memory"):
                # Cluster within synthetic families. Use several different
                # families in each split; keep every family in one split.
                candidates.sort(key=lambda x: (x.target > 8192, x.ids[0], x.ids[1]))
                if k in ("repeat", "contrast"):
                    candidates.sort(key=lambda x: (x.ids[1], x.ids[0]))
            else:
                candidates.sort(key=lambda x: (x.target > 16384, sum(freq[i] - 1 for i in x.ids)))
            used = set()
            for split, count in c["held_out_per_domain"].items():
                wanted, rest = divmod(r * count, sum(sources.values()))
                if rest:
                    raise ValueError(f"bad reservation quota {dom}")
                long_needed = Counter(
                    {8192: count // 5, 16384: count * 3 // 20, 32768: count // 20}
                )
                for x in candidates:
                    if not wanted:
                        break
                    if x.pos in used or any(assigned.get(i, split) != split for i in x.ids):
                        continue
                    if k in ("memory", "history") and x.target not in (2048, 8192):
                        continue
                    if k == "cite":
                        if not long_needed[x.target]:
                            continue
                        long_needed[x.target] -= 1
                    used.add(x.pos)
                    assigned.update(dict.fromkeys(x.ids, split))
                    held[split].append((dom, x.n, [x]))
                    wanted -= 1
                if wanted:
                    raise ValueError(f"{k} missing {wanted} disjoint {split} requests")
    train = {k: [x for x in v if not any(i in assigned for i in x.ids)] for k, v in pools.items()}
    for split in held.values():
        rng.shuffle(split)
    return train, held


class Bin:
    def __init__(self, rows, rng):
        rows = list(rows)
        rng.shuffle(rows)
        self.rows = sorted(rows, key=lambda v: v.n)
        self.lens = [v.n for v in self.rows]

    def cap(self, n):
        return bisect_right(self.lens, n)

    def take(self, i):
        self.lens.pop(i)
        return self.rows.pop(i)


def pack_domain(domain, pools, entries, rng):
    """Interleave strata within a domain; short examples close any gaps.

    Match individual source quotas in tokens, not by number of documents.
    Never truncate a complete turn or use text from a different domain.
    """
    if domain == "long":
        for e in entries:
            rows = pools[e["key"]]
            for cap, number in e["buckets"].items():
                n = int(cap)
                eligible = [x for x in rows if x.target == n and n * 0.975 <= x.n <= n]
                if len(eligible) < number:
                    raise ValueError(
                        f"insufficient long examples {e['key']}/{cap} ({len(eligible)}/{number})"
                    )
                for row in rng.sample(eligible, number):
                    yield domain, n, [row]
        return
    totals = {e["key"]: e["tokens"] for e in entries}
    units = sum(e["updates"] for e in entries)
    bins = {k: Bin(pools[k], rng) for k in totals}
    spent = Counter()
    size = 3584
    for j in range(units):
        batch = []
        gap = size
        while gap:
            usable = {k: b.cap(gap) for k, b in bins.items() if b.cap(gap)}
            if not usable:
                break
            top = max(bins[k].lens[v - 1] for k, v in usable.items())

            def score(k, usable=usable, j=j, top=top, gap=gap):
                # Within a small slot prefer a close fit. Otherwise spread
                # dominant strata evenly and leave smaller rows for later.
                fill = bins[k].lens[usable[k] - 1]
                priority = (totals[k] * (j + 1) / units - spent[k]) / size
                return priority + min(1, (fill - top) / max(gap, 1)) * (0.2 if gap > 1800 else 1)

            k = max(usable, key=score)
            b = bins[k]
            last = usable[k] - 1
            if gap == size or (gap > 1250 and b.lens[last] < gap * 0.97):
                i = rng.randrange(last + 1)
            else:
                i = last
            item = b.take(i)
            spent[k] += item.n
            batch.append(item)
            gap -= item.n
        if not batch:
            raise ValueError(f"{domain} exhausted after {j} units")
        yield domain, size, batch


def plan(pools, c, verbose=True):
    rng = random.Random(c["seed"])
    train, held = reserve(pools, c, rng)
    groups = defaultdict(list)
    for e in c["mixture"]:
        groups[e["domain"]].append(e)
    units = []
    failures = []
    stats = {}
    for domain, entries in groups.items():
        domain_rows = list(pack_domain(domain, train, entries, rng))
        units.extend(domain_rows)
        filled = Counter()
        for _, cap, examples in domain_rows:
            if not (0 < sum(x.n for x in examples) <= cap):
                raise ValueError("overflow or empty pack")
            for x in examples:
                filled[x.src] += x.n
        target = sum(e["tokens"] for e in entries)
        actual = sum(filled.values())
        stats[domain] = dict(
            capacity=target, tokens=actual, units=len(domain_rows), by_source=dict(filled)
        )
        details = {}
        for e in entries:
            k = e["key"]
            details[k] = (round(100 * filled[k] / e["tokens"], 2), sum(x.n for x in train[k]))
        if verbose:
            print(domain, actual, round(100 * actual / target, 2), details, flush=True)
        for e in entries:
            if abs(filled[e["key"]] / e["tokens"] - 1) > 0.02:
                failures.append(e["key"])
        if abs(actual / target - 1) > c["nonpad_tolerance"]:
            failures.append(domain)
    if failures:
        raise ValueError(f"outside non-padding tolerance {failures}")
    rng.shuffle(units)
    return {"train": units, **held}, stats


def math_reference(tok, r):
    """Supervise the final verified box, not the upstream rationale."""
    a, b = r["a"][-1]
    ids = ids_of(r)[a : b - 1].tolist()
    reply = tok.decode(ids, skip_special_tokens=False)
    start = reply.rfind(r"\boxed{")
    if start < 0:
        raise ValueError("missing math answer")
    depth = 1
    stop = start + 7
    while depth and stop < len(reply):
        depth += int(reply[stop] == "{") - int(reply[stop] == "}")
        stop += 1
    enc = tok.encode(reply, add_special_tokens=False)
    if depth or enc.ids != ids:
        raise ValueError("math token alignment")
    inside = [a + j for j, (left, u) in enumerate(enc.offsets) if u > start and left < stop]
    return [[inside[0], inside[-1] + 1]]


def write_packs(folder, root, partitions, stats, inputs, c):
    tok, _ = renderer()
    offsets = 0
    by_split = {}
    with ExitStack() as stack:
        sources = {
            k: stack.enter_context((root / "stage" / f"{k}.jsonl").open("rb")) for k in STRATA
        }
        tokens = stack.enter_context((folder / "tokens.bin").open("xb"))
        index = stack.enter_context((folder / "units.jsonl").open("xb"))
        for key, units in partitions.items():
            start = offsets
            count = 0
            for j, (domain, cap, items) in enumerate(units, 1):
                rows = []
                for x in items:
                    f = sources[x.src]
                    f.seek(x.pos)
                    r = json.loads(f.readline())
                    data = base64.b64decode(r["b"], validate=True)
                    if hashlib.sha256(data).hexdigest() != r["sha"] or len(data) != 4 * x.n:
                        raise ValueError("corrupt pool")
                    record = {
                        k: r[k]
                        for k in ("src", "sha", "kind", "verified", "choice", "a", "n")
                        if k in r
                    }
                    if x.src == "nm4":
                        record["gold_spans"] = math_reference(tok, r)
                    record.update(offset=offsets, keys=x.ids)
                    rows.append(record)
                    tokens.write(data)
                    offsets += x.n
                    count += 1
                desc = dict(partition=key, step=j, domain=domain, capacity=cap, rows=rows)
                index.write((one(desc) + "\n").encode())
            by_split[key] = dict(units=len(units), tokens=offsets - start, examples=count)
    files = {k: sha(folder / k) for k in ("tokens.bin", "units.jsonl")}
    m = dict(
        schema=1,
        config=fingerprint(c),
        inputs=inputs,
        files=files,
        partitions=by_split,
        domains=stats,
    )
    manifest = folder / "manifest.json"
    manifest.write_bytes((one(m) + "\n").encode())
    (folder / "READY").write_bytes((sha(manifest) + "\n").encode())
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument(
        "--preview", action="store_true", help="lexical-only arithmetic check. Never writes a pack"
    )
    opt = p.parse_args()
    c = config()
    root = opt.root
    out = root / "frozen"
    if not opt.preview and out.exists():
        raise FileExistsError(out)
    pools, inputs = load(root, opt.preview)
    batches, stats = plan(pools, c)
    if opt.preview:
        print("PREVIEW ONLY, no output")
        return
    from occ_distill.candidate_b.data import Corpus

    tmp = Path(tempfile.mkdtemp(dir=root, prefix="freezing-"))
    try:
        m = write_packs(tmp, root, batches, stats, inputs, c)
        Corpus(tmp, c).verify()
        tmp.rename(out)
        print(out, m["partitions"], sha(out / "manifest.json"))
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
