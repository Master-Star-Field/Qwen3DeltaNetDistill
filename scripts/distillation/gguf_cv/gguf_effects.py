"""Supplementary checks for the fixed GGUF comparisons. Never use holdout to select an export."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np
from compare import compare, read, rows, same, transfer
from layout import LIMIT, check
from paired import Paired
from run import logp
from sensitivity import simultaneous
from tracking import PROTOCOL, sha, verify, write


def per_byte(difference, saved):
    """Mean KL cost of releasing a decimal MB, with the matching paired interval."""
    check(saved > 0, "a demotion must free bytes")
    return {k: x * 1_000_000 / saved for k, x in difference.items()}


def contrast(paired, scores, target, base, singles):
    """Deviation of a joint intervention from the sum of its separate effects."""
    check(
        len(singles) > 1 and len({*singles, base, target}) == len(singles) + 2,
        "distinct variants expected",
    )
    for tag in [base, target, *singles]:
        paired.validate(scores[tag])
    total = []
    for i, origin in enumerate(scores[base]):
        value = scores[target][i]["kl"] - origin["kl"]
        additive = sum(scores[k][i]["kl"] - origin["kl"] for k in singles)
        total.append(value - additive)
    lo, hi = paired.interval(total)
    return dict(delta=mean(total), low=float(lo), high=float(hi))


def cost_contrasts(paired, samples, freed):
    """Compare mean family-level KL change per MB of additional precision."""
    relative = {}
    for arm, nbytes in freed.items():
        check(nbytes > 0 and arm != 5, "invalid demotion")
        paired.validate(samples[arm])
        paired.validate(samples[5])
        relative[arm] = [
            dict(uid=x["uid"], task=x["task"], kl_per_mb=(x["kl"] - y["kl"]) * 1_000_000 / nbytes)
            for x, y in zip(samples[arm], samples[5], strict=True)
        ]
    return simultaneous(paired, relative, list(combinations(sorted(freed), 2)), "kl_per_mb")


def decisions(teacher, release, selected):
    """Inspect flips and divergences after conditioning the last position on the answer choices."""
    paired = Paired(teacher)
    paired.validate(release)
    paired.validate(selected)
    changed = []
    x, y = [], []
    for t, b, c in zip(teacher, release, selected, strict=True):
        check(
            t["gold"] == b["gold"] == c["gold"]
            and len(t["scores"]) == len(b["scores"]) == len(c["scores"]) >= 2,
            "answer alignment",
        )
        ref = logp(np.asarray(t["scores"]))
        for q, d in ((b, x), (c, y)):
            lp = logp(np.asarray(q["scores"]))
            ordered = np.sort(lp)
            d.append(
                dict(
                    uid=q["uid"],
                    task=q["task"],
                    choice_kl=float(np.exp(ref) @ (ref - lp)),
                    gold_probability=float(np.exp(lp[q["gold"]])),
                    margin=float(ordered[-1] - ordered[-2]),
                )
            )
        if b["pred"] != c["pred"]:
            changed.append(
                dict(
                    uid=t["uid"],
                    task=t["task"],
                    teacher_correct=t["pred"] == t["gold"],
                    toward_teacher=c["pred"] == t["pred"],
                    away_from_teacher=b["pred"] == t["pred"],
                    before_correct=b["pred"] == t["gold"],
                    after_correct=c["pred"] == t["gold"],
                    before_margin=x[-1]["margin"],
                    after_margin=y[-1]["margin"],
                )
            )
    fields = ["choice_kl", "gold_probability", "margin"]
    return dict(
        release={k: mean(z[k] for z in x) for k in fields},
        selected={k: mean(z[k] for z in y) for k in fields},
        paired=paired.difference(y, x, fields),
        flips=changed,
    )


def audit(data, series):
    observations = compare(data, series)
    arms = observations["arms"]
    baseline = arms[5]
    check(
        baseline["tensor_bytes"] == arms[11]["tensor_bytes"] == LIMIT,
        "permutation must preserve budget",
    )
    check(arms[17]["mtp"] == 0 and arms[18]["mtp"] == 0, "unexpected prediction layer")
    for k in (6, 7, 8, 9, 10):
        item = arms[k]
        freed = LIMIT - item["tensor_bytes"]
        item["saved_bytes"] = freed
        item["kl_cost_per_mb"] = per_byte(item["holdout"]["vs_release"]["kl"], freed)
    check(
        sum(arms[k]["saved_bytes"] for k in range(6, 10)) == arms[10]["saved_bytes"], "family sizes"
    )
    main = arms[17]
    winner = observations["selection"]["variant"]
    check(main["variant"] == winner and main["tensor_bytes"] <= LIMIT, "allocation")
    check(main["tensor_bytes"] > arms[18]["tensor_bytes"], "missing promotions")
    main["reassigned_bytes"] = main["tensor_bytes"] - arms[18]["tensor_bytes"]
    main["unspent_bytes"] = LIMIT - main["tensor_bytes"]
    for split in ("screen", "holdout"):
        ids = [k for k in arms if split in arms[k]]
        samples = {k: rows(data / f"annenkov_cv_{k}", split) for k in ids}
        local = rows(data / "annenkov_cv_1", split)
        paired = Paired(samples[5])
        if split == "holdout":
            observations["choices"] = decisions(samples[2], samples[5], samples[17])
        else:
            check(
                arms[12]["tensor_bytes"] == arms[14]["tensor_bytes"], "unmatched allocation budget"
            )
            observations["screen_out_vs_qkv"] = paired.difference(
                samples[14], samples[12], ["kl", "nll"]
            )
        check(
            all(
                same(mean(r["kl"] for r in samples[k]), arms[k][split]["overall"]["kl"])
                for k in ids
            ),
            "KL readback",
        )
        observations[split] = dict(
            backend_choice_drift=paired.choices(samples[5], local),
            backend_nll_drift=paired.difference(samples[5], local, ["nll"]),
            flat_minus_additive_kl=contrast(paired, samples, 10, 5, [6, 7, 8, 9]),
            kl_per_mb_contrasts=cost_contrasts(
                paired, samples, {k: arms[k]["saved_bytes"] for k in (6, 7, 8, 9)}
            ),
            simultaneous_kl=simultaneous(
                paired, samples, [(k, 5) for k in ids if k not in (2, 5, 18)]
            ),
        )
    verify(data / "annenkov_cv_1", full=False)
    check(
        read(data / "annenkov_cv_1/receipt.json")["params"]["panel_sha256"]
        == sha(data / "panel.json"),
        "local panel",
    )
    check(sha(data / "OCC-4B-Q4_K_M.gguf") == PROTOCOL["sha256"]["Q4_K_M"], "release")
    observations["loop60"] = transfer(data)
    return observations


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("series", type=Path)
    cli.add_argument("output", type=Path)
    a = cli.parse_args()
    print(write(a.output, audit(a.data, a.series)))
