"""Rank allocation for the second, independently initialized member of the pair."""

import gc
import math
from statistics import fmean
from collections import defaultdict

import torch

from occ_distill.models.rank_loop import DIMS
from occ_distill.models.loop_delta import PROJECTIONS

from .model import RANKS, WIDTH, ELIGIBLE, budget, check_grid
from .study import profiles
from .protocol import sha, read, fingerprint
from .admission import physical
from .artifacts import atomic
from .rank_probe import KEYS, anchors, probe_record

NAMES = tuple(s.split(".")[-1] for s in PROJECTIONS)


def tile_cost(g, j):
    m, n = DIMS[j]
    return 2 * (2 * (WIDTH * (m + n) + n + 1) + int(g in ELIGIBLE))


def allocate(projections):
    """Move at most one tile per (projection, skip eligibility) stratum.

    A removal cost estimates sensitivity, not the gain from adding a tile.
    Require a positive loss on the recipient and strictly lower cost on the donor.
    """
    expected = {f"{g}.{key}" for g in range(8) for key in NAMES}
    if set(projections) != expected:
        raise ValueError("missing rank intervention")
    grid = [list(RANKS) for _ in range(8)]
    moves = []
    for j, key in enumerate(NAMES):
        for skippable in (False, True):
            costs = []
            for g in range(8):
                if (g in ELIGIBLE) != skippable:
                    continue
                r = projections[f"{g}.{key}"]
                n = tile_cost(g, j)
                cost = r["delta_answer_kl_per_MB"]
                if (
                    r["bytes_if_removed"] != n
                    or not math.isfinite(cost)
                    or not math.isclose(cost, r["delta"]["KL_answer"] * 1e6 / n)
                ):
                    raise ValueError("invalid rank intervention cost")
                costs.append((cost, g))
            low, donor = min(costs)
            high, receiver = max(costs)
            if high <= max(0, low):
                continue
            grid[donor][j] -= WIDTH
            grid[receiver][j] += WIDTH
            moves.append(
                dict(
                    projection=key,
                    donor=donor,
                    receiver=receiver,
                    rank=WIDTH,
                    bytes=tile_cost(donor, j),
                    low=low,
                    high=high,
                )
            )
    check_grid(grid)
    if not moves:
        raise ValueError("no positive rank signal, refusing to repeat the identical architecture")
    return grid, moves


def validation_rows(corpus, c, original):
    """New train examples for the paired step-zero test. Never use dev or test here."""
    used = {key for _, r in original for key in (r["sha"], *r["keys"])}
    pool = defaultdict(list)
    for u in corpus.units["train"]:
        if u["partition"] != "train":
            raise ValueError("rank check uses training records only")
        dom = u["domain"]
        limit = 8193 if dom == "long" else 1025
        for r in u["rows"]:
            if 1 < r["n"] <= limit:
                pool[dom].append(r)
    per_domain = c["rank_transfer"]["check_per_domain"]
    selected = []
    for dom in sorted({x["domain"] for x in c["mixture"]}):
        seen = set()
        candidates = sorted(pool[dom], key=lambda r: fingerprint(["rank-check-v1", r["sha"]]))
        for _ in range(per_domain):
            for r in sorted(candidates, key=lambda r: r["src"] in seen):
                ids = {r["sha"], *r["keys"]}
                if used.isdisjoint(ids):
                    seen.add(r["src"])
                    used.update(ids)
                    selected.append((dom, r))
                    break
            else:
                raise ValueError("not enough separate train-only checks")
    return selected


def resolve(c, series, corpus, parent_identity):
    """Read only sealed training probes and provenance, never benchmark scores."""
    recipe = c["rank_transfer"]
    original = profiles(True)[1]
    if (
        recipe["parent"] != original["name"]
        or recipe["packed_bytes"] != budget()["packed"]
        or c["name"] == original["name"]
        or recipe["tile"] != WIDTH
    ):
        raise ValueError("unexpected dependency or budget")
    root = physical(series / original["name"], series)
    sums = physical(root / "SHA256SUMS.json", root)
    if sha(sums) != read(physical(root / "COMPLETE", root))["sha256"]:
        raise ValueError("unsealed rank parent")
    signatures = read(sums)

    def verified(name):
        item = physical(root / name, root)
        if sha(item) != signatures[name]:
            raise ValueError("parent artifact changed")
        return read(item)

    b = verified("binding.json")
    policy = verified("exports/policy.json")
    parent_key = fingerprint(policy)
    if (
        b["config"] != original
        or b["identity"] != parent_identity
        or policy["student"]["identity"] != parent_identity
        or policy["bytes"]["tensor_bytes"] != recipe["packed_bytes"]
        or b["action"] != "execute"
    ):
        raise ValueError("rank parent does not share this release and protocol")
    diag = verified("runs/rank_probe.json")
    samples = anchors(corpus, original)
    if (
        diag["binding"] != parent_key
        or diag["partition"] != "train"
        or diag["count"] != len(samples)
        or len(samples) != 14
        or diag["width"] != WIDTH
        or diag["predictions"] != sum(r["n"] - 1 for _, r in samples)
    ):
        raise ValueError("invalid rank probe sample")
    grid, moves = allocate(diag["projections"])
    items = []
    for i, (domain, r) in enumerate(samples, 1):
        record = verified(f"runs/rank_probe/{i:04d}.json")
        p = record["payload"]
        if (
            fingerprint(p) != record["sha"]
            or p["binding"] != parent_key
            or p["partition"] != "train"
            or p["id"] != r["sha"]
            or p["domain"] != domain
            or p["source"] != r["src"]
            or p["n"] != r["n"] - 1
            or set(p["scores"]) != set(diag["projections"]) | {"full"}
        ):
            raise ValueError("non-matching rank probe row")
        items.append(p["scores"])
    for name, stat in diag["projections"].items():
        for key in KEYS:
            mean = fmean(z[name][key] - z["full"][key] for z in items)
            if not math.isclose(mean, stat["delta"][key], rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError("rank summary inconsistent with per-example observations")
    checks = validation_rows(corpus, c, samples)
    return dict(
        c,
        rank_grid=grid,
        rank_plan=dict(
            parent_identity=parent_identity,
            probe_sha256=signatures["runs/rank_probe.json"],
            anchors=[r["sha"] for _, r in samples],
            checks=[r["sha"] for _, r in checks],
            moves=moves,
        ),
    )


def paired_initialization(teacher, corpus, c, root, exp):
    """Run both SVD initializations serially before optimizer step 1. No model selection."""
    from .train import progress
    from .engine import initialize

    plan = c["rank_plan"]
    rows = validation_rows(corpus, c, anchors(corpus, c))
    if [r["sha"] for _, r in rows] != plan["checks"]:
        raise ValueError("step-zero inputs changed")
    observations = []

    def score(model):
        model.eval()
        return [probe_record(teacher, model, corpus, r, c, {})["full"] for _, r in rows]

    progress(root, "rank_check", 0, 2)
    # Restore RNG and dispose of the baseline before constructing the real model.
    device = teacher.embed_tokens.weight.device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        baseline = initialize(teacher, corpus, profiles(True)[1])
        control = score(baseline)
        del baseline
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    progress(root, "rank_check", 1, 2)
    student = initialize(teacher, corpus, c)
    candidate = score(student)
    for (domain, row), left, right in zip(rows, control, candidate, strict=True):
        observations.append(dict(id=row["sha"], domain=domain, baseline=left, transfer=right))
    delta = {k: fmean(z["transfer"][k] - z["baseline"][k] for z in observations) for k in KEYS}
    if not all(math.isfinite(x) for x in delta.values()):
        raise ValueError("nonfinite rank check")
    atomic(
        root / "runs/rank_check.json",
        dict(
            step=0,
            partition="train",
            plan=fingerprint(plan),
            rank_grid=c["rank_grid"],
            rows=observations,
            delta=delta,
        ),
    )
    exp.log_metrics({"rank_check/delta_" + k: v for k, v in delta.items()}, step=0)
    progress(root, "rank_check", 2, 2)
    return student.train()
