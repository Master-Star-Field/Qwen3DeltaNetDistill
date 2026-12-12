"""Frozen eight-group student. Choose extra hard sharing only on train, test on dev."""

import copy
import math
import argparse
from pathlib import Path
from collections import Counter

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.models.loop_ties import encode
from occ_distill.training.network import teacher_cache
from occ_distill.training.group_probe import prepare, restore, resolve_source
from occ_distill.training.depth_bridge import assess
from occ_distill.training.loop_recovery import (
    read,
    check_space,
    check_profile,
    source_identity,
    verify_evaluation_files,
)
from occ_distill.evaluation.loader_probe import tensor_hash
from occ_distill.evaluation.core_intervention import bases

GDN = ("in_proj_qkv", "in_proj_z", "out_proj")
FFN = ("gate_proj", "up_proj", "down_proj")
REGIONS = dict(all=GDN + FFN, gdn=GDN, ffn=FFN)
METHODS = ("plain", "input")
PLAN = dict(
    counts=[8, 16, 24, 32],
    regions=list(REGIONS),
    methods=list(METHODS),
    input_floor=0.10,
    kl=0.02,
    ce=0.01,
    hidden_nmse=0.002,
    full_bytes=6664313120,
)
TAGS = tuple(
    (kind, region, count) for kind in METHODS for region in REGIONS for count in PLAN["counts"]
)


def validate(cfg):
    parent = cfg["subset_probe"]["sources"]["all"]
    if (
        cfg["tying"] != PLAN
        or cfg["seed"] != 2926
        or cfg["group_size"] != 64
        or cfg["hard_shared"] != 1
        or cfg["chunk_tokens"] != 512
        or parent["training.pt"]
        != "5e79f84c1cf526f2e80cc98f22e0c58c491a847090de390448bb85257c5817cb"
        or cfg["active_groups"] != list(range(8))
    ):
        raise ValueError("Changed hard-sharing study")


def pass_gate(parent, other):
    return all(
        math.isfinite(parent[k]) and math.isfinite(other[k]) and other[k] <= parent[k] + PLAN[k]
        for k in ("kl", "ce", "hidden_nmse")
    )


def choice(parent, trials, kind):
    rows = [r for r in trials if r["kind"] == kind]
    if (
        kind not in METHODS
        or len(rows) != 12
        or {(r["region"], r["count"]) for r in rows} != {(a, b) for k, a, b in TAGS if k == kind}
    ):
        raise ValueError("Incomplete tie grid")
    if any(
        not all(math.isfinite(z) and z >= 0 for z in r["scores"].values()) or r["saved"] <= 0
        for r in rows
    ):
        raise ValueError("Invalid trial")
    viable = [r for r in rows if pass_gate(parent, r["scores"])]

    # Even on failure confirm one diagnostic, without promoting it.
    def key(r):
        return (
            -r["saved"] if viable else 0,
            r["scores"]["kl"],
            r["scores"]["ce"],
            r["region"],
            r["count"],
        )

    winner = min(viable or rows, key=key)
    return dict(name=winner["name"], passed_train=bool(viable))


def calibration(layers, num_tokens, run):
    counters = Counter()
    sums = {
        k: layer.weight.new_zeros((3, layer.weight.size(1)), dtype=torch.float64)
        for k, layer in layers
    }

    def observer(k):
        def receive(mod, args, kwargs):
            j = kwargs["depth"]
            if type(j) is not int or j not in (0, 1, 2) or args[0].size(-1) != mod.weight.size(1):
                raise ValueError("Unknown visit")
            x = args[0].reshape(-1, mod.weight.size(1)).float()
            sums[k][j].add_(x.square().sum(dim=0, dtype=torch.float64))
            counters[k, j] += len(x)

        return receive

    hooks = []
    try:
        for k, layer in layers:
            hooks.append(layer.register_forward_pre_hook(observer(k), with_kwargs=True))
        result = run()
    finally:
        for h in hooks:
            h.remove()
    if (
        not layers
        or len(sums) != len(layers)
        or counters != Counter({(k, j): num_tokens for k in sums for j in range(3)})
    ):
        raise ValueError("Missing or repeated projection use")
    return result, {k: (x / num_tokens).float() for k, x in sums.items()}


@torch.no_grad()
def intervention(parent, work, moments, kind, region, count):
    if (kind, region, count) not in TAGS or work is parent:
        raise ValueError("Unknown case or shared copy")
    work.load_state_dict(parent.state_dict(), strict=True)
    records = {}
    same = 0
    coordinates = 0
    saved = 0
    for (name, src), (key, dst) in zip(bases(parent), bases(work), strict=True):
        if name != key or src.weight.data_ptr() == dst.weight.data_ptr():
            raise ValueError("Incorrect trial copy")
        label = name.split(".")[-1]
        coordinates += src.weight.numel()
        if label not in REGIONS[region]:
            # Untouched projections never pay for a bitmap.
            continue
        pack, info = encode(src, moments[name], kind, count)
        # Reconstruct the frozen student for this one experiment. The pack is not
        # kept alongside the dense reference during a timed measurement.
        pack.restore(dst)
        valid = 0
        for d in range(3):
            y = dst.effective(d)
            if d == 0:
                base = y
            if d == 1:
                common = base == y
            if d == 2:
                valid = int((common & (base == y)).sum())
        if valid != info["shared"] or valid < info["forced"] or valid < info["previous"]:
            raise ValueError("Decoded sharing does not match the proposed projection")
        before = src.weight.numel() * 2 + src.codes.numel() + src.scales.numel() * 2
        if before - pack.bytes() != (2 * count - 8) * (src.weight.numel() // 64):
            raise ValueError("Storage count disagreement")
        same += valid
        saved += before - pack.bytes()
        records[name] = info
        del pack
    if len(records) != len(REGIONS[region]) * 8 or coordinates != 901775360 or not saved > 0:
        raise ValueError("Wrong scope")
    tot = sum(r["coordinates"] for r in records.values())
    err = sum(r["weighted_error"] for r in records.values())
    energy = sum(r["weighted_energy"] for r in records.values())
    return dict(
        name=f"{kind}-{region}-{count}",
        kind=kind,
        region=region,
        count=count,
        projected_bytes=PLAN["full_bytes"] - saved,
        saved=saved,
        active_fraction=same / tot,
        added_fraction=sum(r["shared"] - r["previous"] for r in records.values()) / coordinates,
        error=math.sqrt(err / energy),
        maps=records,
    )


def report(step, case):
    emit(
        "probe_progress",
        step=step,
        trial=case["name"],
        saved_mib=case.get("saved", 0) / 2**20,
        added_fraction=case.get("added_fraction", 0.0),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        **case["scores"],
    )


@torch.no_grad()
def run(cfg):
    from occ_distill.data.prepare import load_records
    from occ_distill.models.blocks import load_teacher
    from occ_distill.data.holdout_guard import verify_inputs

    validate(cfg)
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
    clean = [r for r, keep in zip(dev, flags, strict=True) if keep]
    source = resolve_source(cfg, "all")
    torch.manual_seed(cfg["seed"])
    atomic_json(out / "probe-config.json", cfg)
    teacher, _ = load_teacher(ROOT)
    parent = restore(teacher, source)
    work = copy.deepcopy(parent)
    layers = bases(parent)
    cache = teacher_cache(teacher, sample, cfg["chunk_tokens"], global_only=True)
    ref, moments = calibration(layers, plan["tokens"], lambda: assess(teacher, parent, cache, cfg))
    ref["name"] = "Loop"
    report(1, ref)
    rows = []
    for i, tag in enumerate(TAGS, 2):
        change = intervention(parent, work, moments, *tag)
        item = dict(**change, **assess(teacher, work, cache, cfg))
        rows.append(item)
        report(i, item)
    decision = {kind: choice(ref["scores"], rows, kind) for kind in METHODS}
    atomic_json(
        out / "probe-screen.json",
        dict(
            sample=plan,
            control=ref,
            trials=rows,
            chosen=decision,
            moment_sha256=tensor_hash(moments.items()),
        ),
    )
    del cache
    cache = teacher_cache(teacher, clean, cfg["chunk_tokens"], global_only=True)
    initial = dict(name="Loop", **assess(teacher, parent, cache, cfg))
    report(26, initial)
    confirm = {}
    for i, kind in enumerate(METHODS, 27):
        pick = decision[kind]
        tag = next(v for v in rows if v["name"] == pick["name"])
        fresh = intervention(parent, work, moments, kind, tag["region"], tag["count"])
        if fresh != {k: tag[k] for k in fresh}:
            raise ValueError("Repeated export disagrees with selection")
        case = dict(**fresh, **assess(teacher, work, cache, cfg))
        case["passed_dev"] = pass_gate(initial["scores"], case["scores"])
        case["eligible"] = case["passed_dev"] and pick["passed_train"]
        confirm[kind] = case
        report(i, case)
    atomic_json(
        out / "probe-results.json",
        dict(
            gpu=torch.cuda.get_device_name(),
            control=initial,
            chosen=decision,
            confirmed=confirm,
            record_ids=[r["record_id"] for r in clean],
        ),
    )
    emit(
        "probe_complete",
        step=28,
        models=28,
        examples=len(sample) + len(clean),
        eligible=sum(int(x["eligible"]) for x in confirm.values()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    tracking.start("tie-probe")
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
