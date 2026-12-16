"""Held-out checkpoint selection for mixed-length loop recovery. No test inputs."""

import math
from statistics import fmean
from collections import Counter

DOMAINS = ("math", "ordering", "replay", "ledger")
REPLAY = frozenset(f"replay_{i}" for i in range(4))
LEDGER = frozenset(("key_lookup", "ordered_ids", "count_tags", "follow_links"))


def domain_of(name):
    if name in ("math", "ordering"):
        return name
    if name in REPLAY:
        return "replay"
    if name in LEDGER:
        return "ledger"
    raise ValueError(f"Unknown validation domain {name}")


def check_validation(profile, records):
    domains = profile["balanced_validation"]
    expected = domains["domain_counts"]
    counts = Counter(domain_of(row["recovery_domain"]) for row in records)
    if set(expected) != set(DOMAINS) or counts != expected:
        raise ValueError("Unexpected validation mixture")
    if len(records) != profile["budget"]["validation"][0]:
        raise ValueError("Wrong validation count")
    if not (0 <= domains["domain_ce_tolerance"] <= 0.02 and 1 <= domains["max_kl_ratio"] <= 1.15):
        raise ValueError("Invalid domain gates")


def add_metrics(sums, counts, record, metrics):
    domain = domain_of(record["recovery_domain"])
    length = len(record["ids"]) - 1
    if length <= 0:
        raise ValueError("Missing validation targets")
    for key in ("kl", "ce", "hidden_nmse"):
        v = metrics[key]
        if not math.isfinite(v) or v < -1e-6:
            raise ValueError("Invalid dev metric")
        sums[f"{domain}_{key}"] += v
        counts[f"{domain}_{key}"] += 1
        if key in ("kl", "ce"):
            # CE & KL are normalized by all next-token targets including chunk boundaries.
            sums[f"token_{key}"] += v * length
            counts[f"token_{key}"] += length


def summarize_domains(metrics, counts, spec):
    for key in ("kl", "ce", "hidden_nmse"):
        for domain in DOMAINS:
            if counts[f"{domain}_{key}"] != spec["domain_counts"][domain]:
                raise ValueError("Incomplete domain evaluation")
        metrics[f"macro_{key}"] = fmean(metrics[f"{d}_{key}"] for d in DOMAINS)


def select_balanced(candidates, initial, profile):
    """Minimize domain-macro KL among eligible trained checkpoints, deterministic fallback."""
    spec = profile["balanced_validation"]
    if sorted(candidates) != profile["validate_steps"] or min(candidates) <= 0:
        raise ValueError("Incorrect recovery candidates")
    for row in (initial, *candidates.values()):
        required = ["kl", "ce", "hidden_nmse"]
        for key in ("kl", "ce", "hidden_nmse"):
            actual = fmean(row[f"{d}_{key}"] for d in DOMAINS)
            if not math.isclose(actual, row[f"macro_{key}"], rel_tol=1e-10):
                raise ValueError("Unverifiable domain mean")
            required += [f"{d}_{key}" for d in DOMAINS]
        if any(not math.isfinite(row[key]) or row[key] < 0 for key in required):
            raise ValueError("Invalid validation values")
    table = {}
    for step, row in candidates.items():
        worst = max(row[f"{d}_kl"] / max(1e-8, initial[f"{d}_kl"]) for d in DOMAINS)
        max_ce = max(row[f"{d}_ce"] - initial[f"{d}_ce"] for d in DOMAINS)
        ok_ce = (
            max_ce <= spec["domain_ce_tolerance"]
            and row["ce"] - initial["ce"] <= profile["dev_ce_tolerance"]
        )
        table[step] = dict(
            worst_kl_ratio=worst,
            max_domain_ce_change=max_ce,
            ce_gate=ok_ce,
            eligible=ok_ce and worst <= spec["max_kl_ratio"],
        )
    eligible = [s for s in candidates if table[s]["eligible"]]
    ce = [s for s in candidates if table[s]["ce_gate"]]

    def key(s):
        row = candidates[s]
        # If all eligible models fail, export a trained diagnostic checkpoint only.
        regret = 0 if eligible else table[s]["worst_kl_ratio"]
        return regret, row["macro_kl"], row["kl"], row["hidden_nmse"], s

    chosen = min(eligible or ce or candidates, key=key)
    return chosen, table
