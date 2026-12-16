"""Immutable inputs, deterministic balanced routes and fixed learning budgets."""

import json
import math
import random
import hashlib
from pathlib import Path
from itertools import combinations

WORKTREE = Path(__file__).resolve().parents[3]
PROFILE = WORKTREE / "configs/distillation/candidate_b.json"
MASKS = tuple(m for n in range(4) for m in combinations(range(2, 7), n))
ROUTER_SPLITS = ("router_fit", "calibration", "dev", "independent")
LIMIT = 2_772_477_952


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def fingerprint(data):
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def config(path=PROFILE):
    c = read(path)
    interval = c["checkpoint_interval"]
    if type(interval) is not int or interval < 0:
        raise ValueError(
            "checkpoint_interval must be zero (final exports only) or a positive integer"
        )
    if interval == 0 and c["min_free_GiB"] < 12:
        raise ValueError("final export requires at least 12 GiB free")
    if c["candidate"] != "B" or c["ranks"] != [128, 64, 256, 128, 256, 256] or c["steps"] != 8000:
        raise ValueError("not the agreed wide B architecture")
    if c["bridge_rank"] != 64 or c["adapter_gate_width"] != 32 or c["packed_limit"] != LIMIT:
        raise ValueError("incompatible tensor budget")
    if (
        c["router"]["groups_zero_based"] != [2, 3, 4, 5, 6]
        or c["router"]["skip_visit_one_based"] != 2
    ):
        raise ValueError("unexpected routes")
    if c["tokens"] != 32_768_000 or sum(x["tokens"] for x in c["mixture"]) != c["tokens"]:
        raise ValueError("invalid token budget")
    if sum(x["updates"] for x in c["mixture"]) != c["steps"]:
        raise ValueError("step budget")
    for x in c["mixture"]:
        if x["tokens"] != sum(int(k) * v for k, v in x["buckets"].items()) or x["updates"] != sum(
            x["buckets"].values()
        ):
            raise ValueError("invalid per-domain budget")
    if c["held_out_per_domain"] != dict(zip(ROUTER_SPLITS, [160, 80, 80, 80], strict=True)):
        raise ValueError("bad reserved partitions")
    route_plan(c)
    return c


def route_plan(c):
    rng = random.Random(c["seed"] + 17)
    plan = []
    for stage in c["schedule"]:
        left, r = stage["steps"]
        if left != 1 + len(plan):
            raise ValueError("non-contiguous route curriculum")
        block = []
        for n, name in enumerate(("one", "two", "three"), 1):
            masks = [m for m in MASKS if len(m) == n]
            count = stage[name]
            if count < 0 or count % len(masks):
                raise ValueError("expected balanced whole mask cycles")
            block.extend(masks * (count // len(masks)))
        rng.shuffle(block)
        plan.extend(block)
        if len(plan) != r:
            raise ValueError("curriculum duration mismatch")
    if len(plan) != c["steps"]:
        raise ValueError("short curriculum")
    # Draw the same masks as B even for the discarded prefix. Every later update
    # therefore compares the exact same rows with the exact same skip pattern.
    fixed = c.get("study", {}).get("full_only_steps", 0)
    plan[:fixed] = [()] * fixed
    return plan


def lr_factor(step, c):
    if not 1 <= step <= c["steps"]:
        raise ValueError("outside training budget")
    warm = c["optimizer"]["warmup"]
    if step <= warm:
        return step / warm
    return 0.55 + 0.45 * math.cos(math.pi * (step - warm) / (c["steps"] - warm))


def short_fraction(step, loss):
    ratio = min(1, max(0, (step - 1) / max(1, loss["short_warmup"] - 1)))
    return loss["short_weight_start"] + ratio * (
        loss["short_weight_end"] - loss["short_weight_start"]
    )
