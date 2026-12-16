"""Exact subset analysis for eight ordered blocks without a surrogate response model."""

import json
import math
import hashlib
import itertools
from statistics import mean

DOMAINS = (
    "frequency",
    "math",
    "replay_0",
    "replay_1",
    "replay_2",
    "replay_3",
    "retrieval",
    "variable_tracking",
)
GROUPS = tuple(range(8))
ALL = (1 << len(GROUPS)) - 1
BASE = (3, 4, 6, 7)
RULE = dict(
    width=512, per_domain=4, domains=list(DOMAINS), max_kl_increase=0.005, max_ce_increase=0.01
)


def members(mask):
    if type(mask) is not int or mask < 0 or mask > ALL:
        raise ValueError("Invalid group mask")
    return [g for g in GROUPS if mask & (1 << g)]


def apply_mask(groups, mask):
    active = members(mask)
    if len(groups) != len(GROUPS) or any(len(m) != 1 for m in groups):
        raise ValueError("Need one intact trained cell for each of the eight groups")
    return [list(m) if g in active else [] for g, m in enumerate(groups)]


def fingerprint(seq):
    return hashlib.sha256(json.dumps(seq, separators=(",", ":")).encode()).hexdigest()


def calibration(rows, dev):
    """Use four non-repeating spans per training domain at fixed relative offsets."""
    if len(rows) != 256 or len(dev) != 34 or len({r["record_id"] for r in rows + dev}) != 290:
        raise ValueError("Unexpected episode split")
    if set(r["recovery_domain"] for r in rows) != set(DOMAINS):
        raise ValueError("Domain drift")
    out = []
    seen = set()
    plan = []
    # Blocking duplicate fragments uses only token identities, never model scores.
    sequences = [" " + " ".join(map(str, row["ids"])) + " " for row in dev]
    for domain in DOMAINS:
        pool = sorted(
            [r for r in rows if r["recovery_domain"] == domain],
            key=lambda r: fingerprint(["occ-groups-36", r["record_id"]]),
        )
        selected = 0
        for row in pool:
            if len(row["ids"]) != len(row["assistant"]):
                raise ValueError("Unaligned target marks")
            count = min(RULE["width"], len(row["ids"]))
            start = (1, 6, 2, 4)[selected] * (len(row["ids"]) - count) // 6
            chunk = slice(start, start + count)
            ids = row["ids"][chunk]
            text = " " + " ".join(map(str, ids)) + " "
            digest = fingerprint(ids)
            if digest in seen or count < 32 or any(text in v for v in sequences):
                continue
            seen.add(digest)
            plan.append(
                dict(
                    domain=domain,
                    record_id=row["record_id"],
                    offset=start,
                    tokens=count,
                    sha256=digest,
                )
            )
            out.append(dict(row, ids=ids, assistant=row["assistant"][chunk]))
            selected += 1
            if selected == RULE["per_domain"]:
                break
        if selected != RULE["per_domain"]:
            raise ValueError("Insufficient independent training fragments for " + domain)
    return out, dict(records=plan, sha256=fingerprint(plan), tokens=sum(p["tokens"] for p in plan))


def contributions(values):
    """Evaluate every marginal exactly, weighted equally by adjacent subset size."""
    if set(values) != set(range(ALL + 1)) or not all(math.isfinite(z) for z in values.values()):
        raise ValueError("Incomplete subset values")
    parts = []
    for g in GROUPS:
        bit = 1 << g
        by_size = [[] for _ in GROUPS]
        for s in range(ALL + 1):
            if not s & bit:
                by_size[s.bit_count()].append(values[s | bit] - values[s])
        marginal = [mean(row) for row in by_size]
        parts.append(
            dict(
                group=g,
                phi=mean(marginal),
                isolated=marginal[0],
                last=marginal[-1],
                by_size=marginal,
            )
        )
    if not math.isclose(
        sum(p["phi"] for p in parts), values[ALL] - values[0], rel_tol=1.0e-10, abs_tol=1.0e-10
    ):
        raise ValueError("Efficiency identity failed")
    pairs = []
    for g, h in itertools.combinations(GROUPS, 2):
        u, v = 1 << g, 1 << h
        terms = [[] for _ in range(len(GROUPS) - 1)]
        for s in range(ALL + 1):
            if not s & (u | v):
                terms[s.bit_count()].append(
                    values[s | u | v] - values[s | u] - values[s | v] + values[s]
                )
        pairs.append(dict(left=g, right=h, interaction=mean(mean(row) for row in terms)))
    return dict(contributions=parts, interactions=pairs)


def choose(scores):
    """Screen by KL alone. A tie is resolved by the smaller integer mask."""
    if set(scores) != set(range(ALL + 1)) or any(not math.isfinite(y) for y in scores.values()):
        raise ValueError("Incomplete screening")
    best = {
        k: min(
            (mask for mask in scores if mask.bit_count() == k),
            key=lambda mask: (scores[mask], mask),
        )
        for k in range(4, 9)
    }
    return {
        "OCC": 0,
        "Loop": None,
        "same4": sum(1 << g for g in BASE),
        **{"best" + str(k): v for k, v in best.items()},
    }


def decision(confirmation):
    if set(confirmation) != {"OCC", "Loop", "same4", "best4", "best5", "best6", "best7", "best8"}:
        raise ValueError("Incomplete confirmation")
    baseline = confirmation["Loop"]
    results = {}
    for k in range(4, 9):
        name = f"best{k}"
        row = confirmation[name]
        estimates = {key: row[key] - baseline[key] for key in ("kl", "ce", "hidden_nmse")}
        if not all(math.isfinite(v) for v in estimates.values()):
            raise ValueError("Nonfinite difference")
        results[name] = dict(
            **estimates,
            eligible=estimates["kl"] <= RULE["max_kl_increase"]
            and estimates["ce"] <= RULE["max_ce_increase"],
        )
    return dict(
        trials=results,
        proposal=max((k for k in range(5, 9) if results[f"best{k}"]["eligible"]), default=None),
    )
