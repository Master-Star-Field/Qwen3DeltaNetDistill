"""Measure how much of a sampled policy can still solve held-out tasks.

Compare several generation budgets on *identical saved samples*. Do not use any
observed answer to generate a new training example or to select a checkpoint.
"""

import math
from random import Random
from statistics import mean
from collections import Counter


def pass_at_k(total, correct, k):
    """Probability that a uniform k-subset of the observed draws has a success."""
    if any(type(x) is not int for x in (total, correct, k)):
        raise ValueError("Integer trajectory counts required")
    if not 0 <= correct <= total or not 1 <= k <= total:
        raise ValueError("Invalid pass@k counts")
    return 1 - math.comb(total - correct, k) / math.comb(total, k)


def summarize_prompt(record):
    if record.get("prefix") != "":
        raise ValueError("Free-response evaluation only")
    keys = ("completion_ids", "responses", "exact", "format_valid", "truncated")
    sizes = {len(record[k]) for k in keys}
    if len(sizes) != 1 or min(sizes) < 2:
        raise ValueError("Unpaired draws")
    n = sizes.pop()
    exact = record["exact"]
    valid = record["format_valid"]
    censored = record["truncated"]
    if not all(type(v) is bool for flag in (exact, valid, censored) for v in flag):
        raise ValueError("Boolean outcomes required")
    if any(good and not parsed for good, parsed in zip(exact, valid, strict=True)):
        raise ValueError("An exact outcome needs a readable answer")
    sequences = record["completion_ids"]
    if any(not ids for ids in sequences):
        raise ValueError("A trajectory has no first action")
    first = Counter(ids[0] for ids in sequences)
    size = sum(exact)
    clean = sum(correct and not cut for correct, cut in zip(exact, censored, strict=True))
    data = {f"pass_{k}": pass_at_k(n, size, k) for k in range(1, n + 1)}
    data.update(
        coverage=float(size > 0),
        finished_coverage=float(clean > 0),
        all_correct=float(size == n),
        strict_mixed=float(0 < size < n),
        valid=mean(valid),
        truncated=mean(censored),
        distinct=len(set(record["responses"])) / n,
        # Pairwise first-action collision, conditioned on the same prompt.
        first_match=sum(v * (v - 1) for v in first.values()) / (n * (n - 1)),
    )
    return data


def paired_support(before, after, *, seed=61511, draws=5000):
    if not before or len(before) != len(after) or draws <= 0:
        raise ValueError("Missing or unequal sample groups")
    n = len(before[0]["exact"])
    results = []
    for a, b in zip(before, after, strict=True):
        if any(
            a[k] != b[k]
            for k in ("id", "prompt_ids", "seed", "kind", "family", "max_new", "temperature")
        ):
            raise ValueError("Inputs or sampling settings differ")
        if len(a["exact"]) != n or len(b["exact"]) != n:
            raise ValueError("Unequal response budgets")
        x, y = summarize_prompt(a), summarize_prompt(b)
        changed = mean(
            float(u[0] != v[0])
            for u, v in zip(a["completion_ids"], b["completion_ids"], strict=True)
        )
        results.append((x, y, changed))
    if len({r["id"] for r in before}) != len(before):
        raise ValueError("Repeated prompt")
    rng = Random(seed)
    transition = Counter((int(a["coverage"]), int(b["coverage"])) for a, b, _ in results)
    metrics = {}
    for key in results[0][0]:
        x = [r[0][key] for r in results]
        y = [r[1][key] for r in results]
        metrics[key] = dict(before=mean(x), after=mean(y), pp=100 * (mean(y) - mean(x)))
        if key in ("coverage", "pass_1", "first_match", "valid", "truncated"):
            diff = [100 * (b - a) for a, b in zip(x, y, strict=True)]
            size = len(diff)
            boot = sorted(sum(rng.choices(diff, k=size)) / size for _ in range(draws))
            metrics[key]["interval"] = [
                boot[int(0.025 * draws)],
                boot[math.ceil(0.975 * draws) - 1],
            ]
    return dict(
        prompts=len(before),
        attempts=n,
        gained=transition[0, 1],
        lost=transition[1, 0],
        both=transition[1, 1],
        neither=transition[0, 0],
        first_changed=mean(r[2] for r in results),
        metrics=metrics,
    )
