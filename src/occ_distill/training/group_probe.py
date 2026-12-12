"""Enumerate trained loop replacements, then confirm calibration picks on sealed dev rows."""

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
from occ_distill.training.network import teacher_cache
from occ_distill.models.loop_delta import make_groups
from occ_distill.data.disjoint_eval import separate
from occ_distill.data.holdout_guard import digest, verify_inputs
from occ_distill.training.depth_bridge import METRICS, assess
from occ_distill.training.group_values import (
    ALL,
    BASE,
    RULE,
    GROUPS,
    choose,
    members,
    decision,
    apply_mask,
    calibration,
    contributions,
)
from occ_distill.training.loop_recovery import (
    read,
    check_space,
    check_profile,
    source_identity,
    verify_evaluation_files,
)


def prepare(rows, dev, cfg):
    protocol = cfg["subset_probe"]
    if cfg["active_groups"] != list(GROUPS) or protocol["rule"] != RULE:
        raise ValueError("Subset protocol drift")
    sample, plan = calibration(rows, dev)
    if {k: plan[k] for k in ("tokens", "sha256")} != protocol["sample"]:
        raise ValueError("Different calibration set")
    flags = separate(rows, dev)
    clean = [r for r, k in zip(dev, flags, strict=True) if k]
    check = dict(
        tokens=sum(len(r["ids"]) for r in clean),
        sha256=digest([r["record_id"] for r in clean]),
        records=len(clean),
    )
    if check != protocol["confirmation"]:
        raise ValueError("Unexpected disjoint membership")
    return sample, plan, flags


def resolve_source(cfg, name, root=ROOT):
    source = cfg["subset_probe"]["sources"][name]
    folder = root.parent / source["folder"]
    allowed = {"Loop": (5, BASE), "all": (26, GROUPS)}
    n, active = allowed[name]
    if (
        folder.resolve() != folder
        or folder.parent != root.parent / f"annekov_sid_noise_test_{n}" / "checkpoints"
        or not folder.name.removeprefix("candidate-").isdecimal()
        or not folder.name.startswith("candidate-")
        or (folder / "READY").resolve() != folder / "READY"
        or not (folder / "READY").is_file()
    ):
        raise ValueError("Invalid subset parent")
    for f in ("training.pt", "channel-selection.json"):
        if (folder / f).resolve() != folder / f or sha256(folder / f) != source[f]:
            raise ValueError("Changed source asset")
    info = read(folder / "channel-selection.json")
    if info["active_groups"] != list(active) or any(
        info["schedules"][str(g)] != [0, 1, 2] for g in active
    ):
        raise ValueError("Unexpected trained schedule")
    return folder, info


def restore(teacher, source):
    folder, info = source
    groups = make_groups(teacher, info, initialize=False).eval().requires_grad_(False)
    state = torch.load(folder / "training.pt", map_location="cpu", weights_only=True, mmap=True)[
        "groups"
    ]
    groups.load_state_dict(state, strict=True)
    return groups


def filtered(rows, keep):
    if any(type(f) is not bool for f in keep):
        raise ValueError("Unknown fold")
    selected = [r for r, take in zip(rows, keep, strict=True) if take]
    if not selected:
        raise ValueError("No confirmation data")
    return {k: mean(r[k] for r in selected) for k in METRICS}


def check_baseline(rows, cfg):
    for name in ("Loop", "best8"):
        ref = cfg["subset_probe"]["reference"][name]
        for k in METRICS:
            if not math.isclose(rows[name]["scores"][k], ref[k], rel_tol=0.005, abs_tol=1.0e-5):
                raise ValueError(f"{name} validation drift on {k}")
    if rows["OCC"]["scores"]["kl"] > 1e-4:
        raise ValueError("Teacher mismatch")


@torch.no_grad()
def screen(teacher, groups, train, cfg):
    cache = teacher_cache(teacher, train, cfg["chunk_tokens"], global_only=True)
    trials = []
    for mask in range(ALL + 1):
        m = assess(teacher, apply_mask(groups, mask), cache, cfg)
        if mask == 0 and m["scores"]["kl"] > 1.0e-4:
            raise ValueError("Empty mask must reproduce OCC")
        trials.append(dict(mask=mask, groups=members(mask), **m))
        emit(
            "probe_progress",
            step=mask + 1,
            mask=mask,
            active=mask.bit_count(),
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            **m["scores"],
        )
    cost = {r["mask"]: r["scores"]["kl"] for r in trials}
    return dict(trials=trials, **contributions(cost), chosen=choose(cost))


@torch.no_grad()
def confirm(teacher, groups, baseline, dev, cfg, choices, flags):
    cache = teacher_cache(teacher, dev, cfg["chunk_tokens"], global_only=True)
    result = {}
    for step, (name, mask) in enumerate(choices.items(), ALL + 2):
        test = baseline if name == "Loop" else apply_mask(groups, mask)
        m = assess(teacher, test, cache, cfg)
        clean = filtered(m["rows"], flags)
        result[name] = dict(**m, clean=clean)
        emit(
            "probe_progress",
            step=step,
            trial=name,
            active=len(BASE) if name == "Loop" else mask.bit_count(),
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            **m["scores"],
            **{"disjoint_" + k: v for k, v in clean.items()},
        )
    check_baseline(result, cfg)
    full = decision({k: v["scores"] for k, v in result.items()})
    clean = decision({k: v["clean"] for k, v in result.items()})
    return dict(confirmation=result, proposals=dict(original=full, clean=clean))


def main():
    from occ_distill.data.prepare import load_records
    from occ_distill.models.blocks import load_teacher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    out = ROOT / "runs"
    path = Path((out / "model-path.txt").read_text().strip())
    manifest = verify_inputs(
        ROOT / "data", ROOT / "data/evaluation", path / "tokenizer.json", cfg["manifest_sha256"]
    )
    check_profile(cfg, manifest)
    verify_evaluation_files(cfg)
    source_identity(path, cfg)
    check_space(6)
    train, dev = load_records("train"), load_records("validation")
    sample, plan, flags = prepare(train, dev, cfg)
    sources = {k: resolve_source(cfg, k) for k in ("all", "Loop")}
    torch.manual_seed(cfg["seed"])
    atomic_json(out / "probe-config.json", cfg)
    teacher, _ = load_teacher(ROOT)
    groups = restore(teacher, sources["all"])
    results = screen(teacher, groups, sample, cfg)
    atomic_json(out / "probe-screen.json", dict(**results, sample=plan))
    gc.collect()
    torch.cuda.empty_cache()
    baseline = restore(teacher, sources["Loop"])
    held = confirm(teacher, groups, baseline, dev, cfg, results["chosen"], flags)
    atomic_json(
        out / "probe-results.json",
        dict(
            **held, fold=flags, record_ids=[r["record_id"] for r in dev], chosen=results["chosen"]
        ),
    )
    emit(
        "probe_complete",
        step=264,
        models=264,
        examples=len(sample) + len(dev),
        max_eligible=held["proposals"]["clean"]["proposal"] or 0,
    )


if __name__ == "__main__":
    tracking.start("group-probe")
    try:
        main()
    finally:
        tracking.finish()
