"""Secondary checks on the frozen Candidate B panel. No model selection or additional inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from candidate_effects import effects
from candidate_plan import KEYS, NATIVE, PACKED, run_name
from layout import LIMIT, check
from paired import Paired
from tracking import sha, write


def simultaneous(paired, by_arm, pairs, key="kl"):
    """Max absolute standardized bootstrap deviations for a single family of contrasts."""
    for rows in by_arm.values():
        paired.validate(rows)
    check(bool(pairs) and len(set(pairs)) == len(pairs), "missing or duplicated contrast")
    contrast = np.column_stack(
        [[x[key] - y[key] for x, y in zip(by_arm[a], by_arm[b], strict=True)] for a, b in pairs]
    ).astype(np.float64)
    check(np.isfinite(contrast).all(), "bad contrast")
    point = contrast.mean(0)
    boot = paired.weights @ contrast
    sd = boot.std(0, ddof=1)
    variable = sd > (1e-14 * np.maximum(1, np.abs(point)))
    radius = np.zeros_like(point)
    critical = 0.0
    if variable.any():
        centered = (boot[:, variable] - point[variable]) / sd[variable]
        critical = float(np.quantile(np.abs(centered).max(1), 0.95))
        radius[variable] = sd[variable] * critical
    intervals = []
    for j, (left, right) in enumerate(pairs):
        intervals.append(
            dict(
                left=left,
                right=right,
                delta=float(point[j]),
                low=float(point[j] - radius[j]),
                high=float(point[j] + radius[j]),
                question_stability=paired.stability(by_arm[left], by_arm[right], key),
            )
        )
    return dict(metric=key, resamples=len(boot), critical=critical, intervals=intervals)


def frontier(items, keys):
    """IDs not strictly dominated under all selected quantities, each minimized."""

    def dominates(a, b):
        return all(a[k] <= b[k] for k in keys) and any(a[k] < b[k] for k in keys)

    return [t for t, v in items.items() if not any(dominates(o, v) for o in items.values())]


def weighted(rows, key):
    counts = np.asarray([q["n_content" if key == "content_kl" else "n"] for q in rows])
    check((counts > 0).all(), "empty answers")
    return float(np.average([q[key] for q in rows], weights=counts))


def audit(data):
    main = effects(data)
    scores, receipts, sign = {}, {}, {}
    for tag in KEYS:
        r = data / run_name(tag)
        meta = json.loads((r / "receipt.json").read_bytes())["params"]
        check(meta["router_active"] is False and meta["full_visits"] == 24, "routing")
        check(meta["tensor_bytes_with_router"] == main["arms"][tag]["payload"], "tensor budget")
        q = json.loads((r / "quantized.json").read_bytes())
        if not sign:
            sign = q
        check(
            q == sign and q["models"][tag] == meta["tensor_bytes_with_router"],
            "mixed projection banks",
        )
        receipts[tag] = sha(r / "COMPLETE")
        split = json.loads((r / "results.json").read_bytes())["scores"]["new"]["rows"]
        check(len(split) == 60 and sum(v["n"] for v in split) == 2561, "frozen subset")
        scores[tag] = split
    check(all(q["kl"] == 0 and q["match"] == 1 for q in scores[NATIVE]), "reference divergence")
    paired = Paired(scores[PACKED])
    eligible = [k for k in KEYS if k != NATIVE]
    vs_base = [(t, PACKED) for t in eligible if t != PACKED]
    pairs = vs_base + [
        ("Protect", "ProtectFlip"),
        ("KM_attention", "KM_flip"),
        ("Protect", "Down16"),
        ("Protect", "V16"),
        ("K6_vocab_W8_attention", "K6_vocab"),
        ("KM_attention", "K4_attention"),
        ("KM_flip", "K4_attention"),
        ("K6_attention", "KM_attention"),
    ]
    table = {}
    for tag in eligible:
        arm = main["arms"][tag]
        check(arm["payload"] <= LIMIT, "outside cap")
        v = arm["overall"]
        table[tag] = dict(
            number=run_name(tag),
            bytes=arm["payload"],
            delta_bytes=arm["payload"] - main["arms"][PACKED]["payload"],
            kl=v["kl"],
            ce=v["ce"],
            content_kl=v["content_kl"],
            token_kl=weighted(scores[tag], "kl"),
            token_ce=weighted(scores[tag], "ce"),
            token_content_kl=weighted(scores[tag], "content_kl"),
            task_means={
                t: mean(scores[tag][i]["kl"] for i in ids) for t, ids in paired.groups.items()
            },
        )
    return dict(
        split="new dev only",
        n=60,
        seal_sha256=receipts,
        bank=sign,
        table=table,
        frontier={k: frontier(table, ["bytes", k]) for k in ("kl", "token_kl", "ce")},
        joint_kl=simultaneous(paired, scores, pairs),
        joint_ce=simultaneous(paired, scores, pairs, "ce"),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    print(write(a.output, audit(a.data)))
