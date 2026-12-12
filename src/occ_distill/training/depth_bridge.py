"""Calibrate 12 residual substitutions, then assess independent two-visit schedules."""

import gc
import math
import argparse
from pathlib import Path
from statistics import mean

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.paths import ROOT
from occ_distill.runtime.events import emit
from occ_distill.training.network import geometry, sequence, attention, replacement, teacher_cache
from occ_distill.models.loop_delta import DEFAULT_SCHEDULE, make_groups
from occ_distill.data.holdout_guard import digest, verify_inputs
from occ_distill.models.depth_bridge import ResidualMoments, VisitSubstitution
from occ_distill.training.loop_recovery import (
    read,
    depth_safe,
    check_space,
    check_profile,
    probe_records,
    source_identity,
    verify_evaluation_files,
)

METRICS = ("kl", "hidden_nmse", "ce")
MODES = ("skip", "ridge")
GROUPS = (3, 4, 6, 7)


def verify_config(cfg):
    value = cfg["bridge"]
    if tuple(cfg["active_groups"]) != GROUPS or (
        value["tokens"],
        value["width"],
        value["ridge"],
    ) != (61224, 256, 0.01):
        raise ValueError("Unpinned calibration design")
    if cfg["depth_tolerance"] != {"kl": 0.001, "ce": 0.002, "hidden_nmse": 0.0002} or set(
        value["reference"]
    ) != set(METRICS):
        raise ValueError("Changed depth gate")
    if value["source"]["folder"] != "annekov_sid_noise_test_5/checkpoints/candidate-256":
        raise ValueError("Changed loop source")


def split(rows, dev, cfg):
    sample = probe_records(dev)
    train_ids = [r["record_id"] for r in rows]
    valid_ids = [r["record_id"] for r in dev]
    short_ids = {r["record_id"] for r in sample}
    if (len(rows), len(dev), len(set(train_ids + valid_ids)), len(short_ids)) != (256, 34, 290, 4):
        raise ValueError("Wrong training or validation identities")
    subset = [r["ids"][: cfg["bridge"]["width"]] for r in rows]
    if (
        sum(map(len, subset)) != cfg["bridge"]["tokens"]
        or digest(subset) != cfg["bridge"]["ids_sha256"]
    ):
        raise ValueError("Changed calibration input")
    return subset, sample, [r for r in dev if r["record_id"] not in short_ids]


def choose(screen):
    if len(screen) != 24 or {(v["mode"], v["group"], v["depth"]) for v in screen.values()} != {
        (m, g, d) for m in MODES for g in GROUPS for d in DEFAULT_SCHEDULE
    }:
        raise ValueError("Missing depth candidate")
    out = {}
    for mode in MODES:
        ids = [k for k, v in screen.items() if v["mode"] == mode]
        valid = [k for k in ids if screen[k]["passed"]]

        def order(k):
            v = screen[k]
            return tuple(v["scores"][j] for j in METRICS) + (v["group"], v["depth"])

        out[mode] = [min(ids, key=order)]
        if valid and min(valid, key=order) not in out[mode]:
            out[mode].append(min(valid, key=order))
    return out


def restore(teacher, cfg):
    c = cfg["bridge"]["source"]
    path = ROOT.parent / c["folder"]
    if (
        path.resolve() != path
        or not path.is_relative_to(ROOT.parent)
        or not (path / "READY").is_file()
    ):
        raise ValueError("Missing source")
    for f in ("training.pt", "channel-selection.json"):
        if (path / f).resolve() != path / f or sha256(path / f) != c[f]:
            raise ValueError("Changed source asset")
    info = read(path / "channel-selection.json")
    if info["active_groups"] != cfg["active_groups"] or any(
        info["schedules"][str(g)] != [0, 1, 2] for g in GROUPS
    ):
        raise ValueError("Not a full schedule")
    groups = make_groups(teacher, info, initialize=False).eval().requires_grad_(False)
    state = torch.load(path / "training.pt", map_location="cpu", weights_only=True, mmap=True)[
        "groups"
    ]
    groups.load_state_dict(state, strict=True)
    return groups


@torch.no_grad()
def calibrate(teacher, groups, train, cfg):
    from occ_distill.models.blocks import State

    device = teacher.embed_tokens.weight.device
    metrics = {}
    matrices = {}
    moments = {}
    width = teacher.embed_tokens.weight.shape[1]
    units = [list(g) for g in groups]
    for g in GROUPS:
        moments[g] = [ResidualMoments(width, device) for _ in DEFAULT_SCHEDULE]
        units[g] = [VisitSubstitution(groups[g][0], collect=moments[g])]
    for i, ids in enumerate(train):
        state = State()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, valid, mask, rope = geometry(teacher, torch.tensor([ids]), 0)
            for g in range(8):
                h = replacement(teacher, units, g, h, state, valid)
                if g < 7:
                    h = attention(teacher, g, h, state, valid, mask, rope)
        if (i + 1) % 64 == 0:
            emit("depth_fit", step=0, records=i + 1)
    target = ROOT / "checkpoints" / "bridge"
    target.mkdir(parents=True)
    for g in GROUPS:
        for j in DEFAULT_SCHEDULE:
            key = f"g{g}-d{j}"
            obj, stat = moments[g][j].fit(regularization=cfg["bridge"]["ridge"])
            if stat["rows"] != cfg["bridge"]["tokens"]:
                raise ValueError("Wrong number of calibration rows")
            path = target / (key + ".pt")
            torch.save({k: v.cpu() for k, v in obj.items()}, path)
            restored = torch.load(path, map_location=device, weights_only=True)
            if set(restored) != set(obj) or not all(
                torch.equal(restored[k], x) for k, x in obj.items()
            ):
                raise ValueError("Residual coefficients failed reload")
            matrices[key] = restored
            metrics[key] = dict(**stat, sha256=sha256(path), bytes=path.stat().st_size)
    atomic_json(target / "manifest.json", dict(profile=digest(cfg), matrices=metrics))
    return matrices, metrics


@torch.no_grad()
def assess(teacher, groups, episodes, cfg):
    samples = []
    for chunks in episodes:
        sample = sequence(teacher, groups, chunks, cfg, phase="global")
        val = {k: float(sample[k]) for k in METRICS}
        if not all(math.isfinite(x) for x in val.values()):
            raise ValueError("Nonfinite student prediction")
        samples.append(val)
    return dict(scores={k: mean(r[k] for r in samples) for k in METRICS}, rows=samples)


def altered(groups, g, j, coef):
    units = [list(m) for m in groups]
    units[g] = [VisitSubstitution(groups[g][0], skip=j, coefficients=coef)]
    return units


def evaluate(teacher, groups, matrices, short, rest, cfg):
    first = teacher_cache(teacher, short, cfg["chunk_tokens"], global_only=True)
    baseline = assess(teacher, groups, first, cfg)
    ref = cfg["bridge"]["reference"]
    for k in METRICS:
        if not math.isclose(baseline["scores"][k], ref[k], rel_tol=0.005, abs_tol=1e-5):
            raise ValueError(f"Baseline drift {k}: {baseline['scores'][k]} vs {ref[k]}")
    tests = {}
    for g in GROUPS:
        for j in DEFAULT_SCHEDULE:
            key = f"g{g}-d{j}"
            for mode in MODES:
                group = altered(groups, g, j, matrices[key] if mode == "ridge" else None)
                value = assess(teacher, group, first, cfg)
                passed = depth_safe(baseline["scores"], value["scores"], cfg)
                name = mode + "-" + key
                tests[name] = dict(group=g, depth=j, mode=mode, passed=passed, **value)
                emit(
                    "probe_progress",
                    step=len(tests),
                    trial=name,
                    eligible=int(passed),
                    peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                    **value["scores"],
                )
    choices = choose(tests)
    del first
    second = teacher_cache(teacher, rest, cfg["chunk_tokens"], global_only=True)
    check = assess(teacher, groups, second, cfg)
    holdout = {}
    for mode, keys in choices.items():
        for name in keys:
            k = tests[name]
            m = matrices[name.removeprefix("ridge-")] if mode == "ridge" else None
            group = altered(groups, k["group"], k["depth"], m)
            value = assess(teacher, group, second, cfg)
            passed = depth_safe(check["scores"], value["scores"], cfg)
            holdout[name] = dict(passed=passed, eligible=passed and k["passed"], **value)
            emit(
                "depth_holdout/" + name,
                step=25,
                eligible=int(holdout[name]["eligible"]),
                **value["scores"],
            )
    return dict(
        screen_base=baseline,
        screen=tests,
        selected=choices,
        confirmation_base=check,
        confirmation=holdout,
    )


def main():
    from occ_distill.data.prepare import load_records
    from occ_distill.models.blocks import load_teacher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    out = ROOT / "runs"
    path = Path((out / "model-path.txt").read_text().strip())
    verify_config(cfg)
    manifest = verify_inputs(
        ROOT / "data", ROOT / "data/evaluation", path / "tokenizer.json", cfg["manifest_sha256"]
    )
    check_profile(cfg, manifest)
    verify_evaluation_files(cfg)
    source_identity(path, cfg)
    check_space(6)
    train, short, rest = split(load_records("train"), load_records("validation"), cfg)
    torch.manual_seed(cfg["seed"])
    atomic_json(out / "probe-config.json", cfg)
    teacher, _ = load_teacher(ROOT)
    groups = restore(teacher, cfg)
    matrices, stats = calibrate(teacher, groups, train, cfg)
    gc.collect()
    torch.cuda.empty_cache()
    result = evaluate(teacher, groups, matrices, short, rest, cfg)
    atomic_json(
        out / "probe-results.json",
        dict(
            **result,
            matrices=stats,
            first=[r["record_id"] for r in short],
            second=[r["record_id"] for r in rest],
        ),
    )
    emit(
        "probe_progress",
        step=25,
        confirmed=len(result["confirmation"]),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        eligible=sum(int(z["eligible"]) for z in result["confirmation"].values()),
    )
    emit("probe_complete", step=25, models=25, examples=len(short) + len(rest))


if __name__ == "__main__":
    tracking.start("depth-bridge")
    try:
        main()
    finally:
        tracking.finish()
