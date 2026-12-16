"""Checksummed, read-only corpus and isolation of independently packed examples."""

import re
import json
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np

from .protocol import ROUTER_SPLITS, sha, read, fingerprint


def check_row(record, ids):
    if (
        record["n"] != len(ids)
        or len(ids) < 2
        or ids.max() >= 248320
        or hashlib.sha256(ids.tobytes()).hexdigest() != record["sha"]
    ):
        raise ValueError("corrupt token record")
    previous = 1
    if not record["a"]:
        raise ValueError("missing target")
    for start, end in record["a"]:
        if not previous <= start < end <= len(ids) or ids[end - 1] not in (248044, 248046):
            raise ValueError("invalid target span")
        previous = end
    if "gold_spans" in record:
        if not record["verified"] or not record["gold_spans"]:
            raise ValueError("empty verified answer")
        for a, b in record["gold_spans"]:
            if not any(left <= a < b <= u for left, u in record["a"]):
                raise ValueError("gold outside response")
    if "choice" in record:
        choices, positive = (record["choice"][k] for k in ("all", "positive"))
        if (
            len(set(choices)) != len(choices)
            or not set(positive) < set(choices)
            or min(choices) < 0
            or max(choices) >= 248320
            or not record["verified"]
            or ids[record["a"][-1][0]] not in positive
        ):
            raise ValueError("invalid choice target")


class Corpus:
    def __init__(self, folder, c):
        self.path = Path(folder)
        self.c = c
        self.signature = sha(self.path / "manifest.json")
        if (self.path / "READY").read_text().strip() != self.signature:
            raise ValueError("unfinished corpus")
        self.meta = read(self.path / "manifest.json")
        if self.meta["schema"] != 1 or self.meta["config"] != fingerprint(c):
            raise ValueError("wrong corpus/config")
        if set(self.meta["files"]) != {"units.jsonl", "tokens.bin"}:
            raise ValueError("unexpected data files")
        for key, sig in self.meta["files"].items():
            if sha(self.path / key) != sig:
                raise ValueError(f"data checksum failed {key}")
        self.data = np.memmap(self.path / "tokens.bin", dtype="<u4", mode="r")
        self.units = {k: [] for k in ("train", *ROUTER_SPLITS)}
        with (self.path / "units.jsonl").open("rb") as f:
            for line in f:
                u = json.loads(line)
                self.units[u["partition"]].append(u)

    def tokens(self, row):
        p = row["offset"]
        return self.data[p : p + row["n"]]

    def verify(self):
        c = self.c
        domains = {e["key"]: e["domain"] for e in c["mixture"]}
        desired = Counter()
        buckets = Counter()
        for item in c["mixture"]:
            desired[item["domain"]] += item["tokens"]
            for n, count in item["buckets"].items():
                buckets[item["domain"], int(n)] += count
        if not re.fullmatch("[a-f0-9]{64}", self.meta["inputs"].get("evidence", "")):
            raise ValueError("missing proof for prior evaluation and search documents")
        if set(self.meta["inputs"]["filters"]) != set(domains):
            raise ValueError("incomplete input provenance")
        if any(not {"lex", "sem"} <= set(v) for v in self.meta["inputs"]["filters"].values()):
            raise ValueError("both leakage gates are mandatory")
        seen = set()
        keys = {}
        by_domain = defaultdict(Counter)
        actual = Counter()
        by_split = {}
        offset = 0
        for split, units in self.units.items():
            start = offset
            count = 0
            h = Counter()
            for j, u in enumerate(units, 1):
                dom, cap = u["domain"], u["capacity"]
                h[dom] += 1
                if u["step"] != j or not u["rows"] or sum(r["n"] for r in u["rows"]) > cap:
                    raise ValueError("invalid update")
                if split == "train":
                    actual[dom, cap] += 1
                elif len(u["rows"]) != 1:
                    raise ValueError("held-out items must be separate")
                for r in u["rows"]:
                    if (
                        r["offset"] != offset
                        or domains[r["src"]] != dom
                        or r["sha"] in seen
                        or r["sha"] not in r["keys"]
                        or len(r["keys"]) < 3
                    ):
                        raise ValueError("offset, domain or duplicate record error")
                    seen.add(r["sha"])
                    if any(keys.setdefault(key, split) != split for key in r["keys"]):
                        raise ValueError("cross-split contamination")
                    check_row(r, self.tokens(r))
                    if split == "train":
                        by_domain[dom][r["src"]] += r["n"]
                    offset += r["n"]
                    count += 1
            if split != "train" and h != {k: c["held_out_per_domain"][split] for k in desired}:
                raise ValueError(f"incomplete {split} partition")
            by_split[split] = dict(units=len(units), tokens=offset - start, examples=count)
        if actual != buckets or by_split != self.meta["partitions"] or offset != len(self.data):
            raise ValueError("inconsistent manifest counts")
        for dom, target in desired.items():
            v = sum(by_domain[dom].values())
            if (
                abs(v / target - 1) > c["nonpad_tolerance"]
                or v != self.meta["domains"][dom]["tokens"]
                or by_domain[dom] != self.meta["domains"][dom]["by_source"]
            ):
                raise ValueError(f"invalid token balance {dom}")
        for item in c["mixture"]:
            actual_source = by_domain[item["domain"]][item["key"]]
            if abs(actual_source / item["tokens"] - 1) > c["nonpad_tolerance"]:
                raise ValueError("source balance changed")
        return by_split

    def init_stream(self):
        """Balanced train-only prefixes, no reference or router leakage."""
        per = Counter()
        for e in self.c["mixture"]:
            per[e["domain"]] += e["tokens"]
        target = self.c["calibration_tokens"]
        rest = {k: int(v * target / self.c["tokens"]) for k, v in per.items()}
        rest["tool"] += target - sum(rest.values())
        for unit in self.units["train"]:
            for r in unit["rows"]:
                d = unit["domain"]
                size = min(r["n"], rest[d], 2048)
                if size:
                    yield self.tokens(r)[:size]
                    rest[d] -= size
            if not any(rest.values()):
                return
        raise ValueError("not enough calibration tokens in train")


def microbatches(unit, c):
    """Right-pad only within similar lengths; use a fresh cache per batch."""
    group = []
    for r in sorted(unit["rows"], key=lambda r: r["n"], reverse=True):
        if group and (len(group) >= c["max_batch"] or r["n"] * 4 < group[0]["n"] * 3):
            yield group
            group = []
        group.append(r)
    if group:
        yield group


def denominators(unit):
    all_tokens = answers = gold = 0
    for r in unit["rows"]:
        all_tokens += r["n"] - 1
        n = sum(end - start for start, end in r["a"])
        answers += n
        if r["verified"]:
            gold += 1 if "choice" in r else sum(b - a for a, b in r.get("gold_spans", r["a"]))
    if not all_tokens or not answers:
        raise ValueError("no targets")
    return all_tokens, answers, gold


def collate(corpus, rows, device, chunk_tokens):
    """Labels and masks at position t refer to the token at t+1."""
    import torch

    lengths = [r["n"] - 1 for r in rows]
    width = max(lengths)
    ids = np.zeros((len(rows), width + 1), dtype=np.int64)
    answers = np.zeros((len(rows), width), dtype=np.bool_)
    verified = np.zeros_like(answers)
    choices = []
    for j, r in enumerate(rows):
        ids[j, : r["n"]] = corpus.tokens(r)
        for a, b in r["a"]:
            answers[j, a - 1 : b - 1] = True
        if "choice" in r:
            choices.append((j, r["a"][-1][0] - 1, r["choice"]))
        elif r["verified"]:
            for a, b in r.get("gold_spans", r["a"]):
                verified[j, a - 1 : b - 1] = True
    seq = torch.from_numpy(ids).to(device)
    ans = torch.from_numpy(answers).to(device)
    gold = torch.from_numpy(verified).to(device)
    lengths_t = torch.tensor(lengths, device=device)
    step = max(1, chunk_tokens // len(rows))
    for left in range(0, width, step):
        u = min(width, left + step)
        yield dict(
            ids=seq[:, left:u],
            labels=seq[:, left + 1 : u + 1],
            answers=ans[:, left:u],
            gold=gold[:, left:u],
            choices=[(j, pos - left, c) for j, pos, c in choices if left <= pos < u],
            offset=left,
            lengths=lengths_t,
            valid_n=sum(min(u, v) - min(left, v) for v in lengths),
        )
