"""Opt-in B+ experiment. Never mutate the release used to build the corpus."""

import re
import math
from copy import deepcopy
from statistics import fmean

from .protocol import PROFILE, read, config, fingerprint

PLUS = PROFILE.with_name("candidate_b_plus.json")
RANK = PROFILE.with_name("candidate_b_rank.json")


def profiles(plus=False, *, rank=False):
    """The first config authenticates the data. The second binds this particular worker."""
    base = config()
    if plus and rank:
        raise ValueError("select only one training recipe")
    if not plus and not rank:
        return base, base
    release, trial = extended(base, read(PLUS))
    if rank:
        recipe = read(RANK)
        if (
            recipe
            != {
                "schema": 1,
                "name": "annekov_sid_noise_test_108",
                "parent": trial["name"],
                "tile": 32,
                "score": "delta_answer_kl_per_MB",
                "check_per_domain": 2,
                "packed_bytes": 2631134260,
            }
            or trial["name"] != "annekov_sid_noise_test_107"
        ):
            raise ValueError("unexpected rank transfer recipe")
        trial.update(candidate="B-rank", name=recipe["name"], rank_transfer=recipe)
        trial["study"]["name"] = trial["name"]
    return release, trial


def extended(base, recipe):
    if (
        set(recipe)
        != {
            "schema",
            "name",
            "base_release",
            "full_only_steps",
            "short_ramp_steps",
            "protect_verified",
            "verified_margin",
            "verified_gap_weight",
            "bridge_update_weight",
            "bridge_floor",
            "dev_ablation",
            "rank_probe_per_domain",
        }
        or type(recipe["schema"]) is not int
        or recipe["schema"] != 1
    ):
        raise ValueError("unexpected study settings")
    fields = recipe["base_release"]
    if (
        not isinstance(fields, dict)
        or set(fields) != {"name", "checkpoint_interval", "min_free_GiB"}
        or not isinstance(fields["name"], str)
        or not re.fullmatch(r"[a-zA-Z0-9_-]+", fields["name"])
        or type(fields["checkpoint_interval"]) is not int
        or type(fields["min_free_GiB"]) is not int
        or fields["checkpoint_interval"] != 0
        or fields["min_free_GiB"] < 12
    ):
        raise ValueError("reuse only the approved final-only data release")
    if (
        not isinstance(recipe["name"], str)
        or not re.fullmatch(r"annekov_sid_noise_test_\d+", recipe["name"])
        or recipe["name"]
        in (
            base["name"],
            fields["name"],
        )
    ):
        raise ValueError("the study needs a distinct name")
    if base["candidate"] != "B" or "study" in base:
        raise ValueError("expected original B")
    full = recipe["full_only_steps"]
    ramp = recipe["short_ramp_steps"]
    if (
        type(full) is not int
        or type(ramp) is not int
        or full < 0
        or ramp < 2
        or full + ramp > base["steps"]
    ):
        raise ValueError("invalid depth curriculum")
    for key in ("protect_verified", "dev_ablation"):
        if type(recipe[key]) is not bool:
            raise ValueError("explicit study flags required")
    for key in ("verified_margin", "verified_gap_weight", "bridge_update_weight", "bridge_floor"):
        value = recipe[key]
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("invalid study coefficient")
    if recipe["bridge_floor"] <= 0:
        raise ValueError("the recovery loss needs a positive floor")
    count = recipe["rank_probe_per_domain"]
    if type(count) is not int or not 0 <= count <= 2:
        raise ValueError("rank diagnostics allow up to two train examples per domain")
    release = deepcopy(base)
    release.update(fields)
    trial = deepcopy(release)
    trial.update(
        candidate="B+",
        name=recipe["name"],
        study=deepcopy(recipe),
        data_config_sha256=fingerprint(release),
    )
    trial["loss"].update(
        short_warmup=ramp,
        protect_verified=recipe["protect_verified"],
        verified_margin=recipe["verified_margin"],
        verified_gap=recipe["verified_gap_weight"],
        bridge_update=recipe["bridge_update_weight"],
        bridge_floor=recipe["bridge_floor"],
    )
    return release, trial


def dev_metrics(rows, c):
    """Paired, diagnostic only. No test examples and no router selection."""
    from .routing import RISK_KEYS, scales

    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("expected unique dev observations")
    limits = dict(zip(RISK_KEYS, scales(c), strict=True))
    out = {}
    gold = [r for r in rows if r["verified_positions"]]
    out["dev/verified_requests"] = len(gold)
    if gold:
        for branch in ("full", "short"):
            for key in ("gold_error", "gold_recovered", "gold_lost"):
                out[f"dev/{branch}/{key}"] = fmean(r[branch][key] for r in gold)
    for key, part in [
        ("paired", rows),
        *((f"depth_{24 - i}", [r for r in rows if len(r["route"]) == i]) for i in range(1, 4)),
        *(
            (f"domain_{d}", [r for r in rows if r["domain"] == d])
            for d in sorted({r["domain"] for r in rows})
        ),
    ]:
        if not part:
            continue
        head = f"dev/{key}/"
        out[head + "count"] = len(part)
        for metric in RISK_KEYS:
            out[head + "delta_" + metric] = fmean(
                r["short"][metric] - r["full"][metric] for r in part
            )
            if c["study"]["dev_ablation"]:
                # Negative values mean that keeping the learned bridge helped.
                out[head + "bridge_delta_" + metric] = fmean(
                    r["short"][metric] - r["bypass"][metric] for r in part
                )
        out[head + "within_limits"] = fmean(
            all(r["short"][k] - r["full"][k] <= limit for k, limit in limits.items()) for r in part
        )
    if not all(math.isfinite(x) for x in out.values()):
        raise ValueError("nonfinite dev estimates")
    return out
