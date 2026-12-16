"""Internal diagnostic of correlation-aware correction coding, no benchmark labels."""

import copy
import argparse
from pathlib import Path
from collections import Counter

import torch

from occ_distill.models import visit_tables as tables
from occ_distill.models import visit_shrinkage as shrinkage
from occ_distill.models import visit_covariance as cov
from occ_distill.runtime import tracking
from occ_distill.training import tie_probe as base
from occ_distill.training import table_probe as reference
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.models.loop_delta import LoopDeltaDecoder

BYTES = reference.BYTES
progress = reference.progress
MODES = ("matched", "diagonal", "block", "oas")
TOKENS = 14693
PLAN = dict(
    modes=list(MODES),
    damp=0.05,
    width=64,
    passes=2,
    calibration_tokens=TOKENS,
    min_saving=0.45,
    rules="eq23_uncentered",
)


def validate(cfg):
    reference.validate(cfg)
    if cfg["covariance"] != PLAN or cov.DAMP != PLAN["damp"] or cov.WIDTH != PLAN["width"]:
        raise ValueError("Changed correlation-aware experiment")


@torch.no_grad()
def collect(layers, num_tokens, run):
    """Observe the two later inputs only. Never collect activations on dev."""
    layers = list(layers)
    if not layers or len({k for k, _ in layers}) != len(layers):
        raise ValueError("Missing or repeated projection")
    sums = {}
    counts = Counter()

    def observer(k):
        def receive(mod, args, kwargs):
            j = kwargs["depth"]
            if type(j) is not int or j not in (0, 1, 2) or args[0].size(-1) != mod.weight.size(1):
                raise ValueError("Unknown visit")
            if j:
                x = args[0].reshape(-1, mod.weight.size(1)).float()
                if (k, j) not in sums:
                    sums[k, j] = x.new_zeros((x.size(1), x.size(1)))
                sums[k, j].addmm_(x.T, x)
                counts[k, j] += len(x)

        return receive

    hooks = []
    try:
        for k, m in layers:
            hooks.append(m.register_forward_pre_hook(observer(k), with_kwargs=True))
        score, moments = base.calibration(layers, num_tokens, run)
    finally:
        for h in hooks:
            h.remove()
    expected = Counter({(k, j): num_tokens for k, _ in layers for j in (1, 2)})
    if counts != expected or set(sums) != set(expected):
        raise ValueError("Incomplete Gram calibration")
    for (k, j), h in sums.items():
        energy = moments[k][j]
        if not torch.allclose(h.diagonal() / num_tokens, energy, atol=1.0e-10, rtol=1.0e-4):
            raise ValueError("Moment mismatch")
        # Independent GEMM accumulation can differ in near-zero off-diagonals.
        # Check in units of channel RMS, then keep the exact symmetric part.
        rms = h.diagonal().sqrt()
        for start in range(0, len(h), 512):
            part = slice(start, start + 512)
            if ((h[part] - h.T[part]).abs() > 2.0e-5 * rms[part, None] * rms + 1.0e-12).any():
                raise ValueError("Gram asymmetry outside rounding tolerance")
        sums[k, j] = (h + h.T) * 0.5
    return score, moments, sums


def fingerprints(packet):
    return dict(
        control=base.tensor_hash(
            [("centers", packet.centers), ("step", packet.step), ("index", packet.index)]
        ),
        codes=base.tensor_hash([("codes", packet.codes)]),
    )


@torch.no_grad()
def reencode(src, imp, grams, name, mode):
    if mode not in MODES:
        raise ValueError("Unexpected method")
    core = src.effective(0)
    if imp.shape != (3, core.shape[1]) or not torch.isfinite(imp).all() or (imp < 0).any():
        raise ValueError("Invalid input profiles")
    values = [core]
    visits = []
    for depth in (1, 2):
        target = src.effective(depth)
        original = tables.encode(core, target, imp[depth])
        seed = fingerprints(original)
        if mode == "matched":
            packet = original
            trace = {}
        else:
            matrix = grams[name, depth]
            if mode == "oas":
                matrix, info = shrinkage.shrink(matrix, TOKENS)
            packet, trace = cov.improve(
                core, target, original, matrix, "full" if mode == "oas" else mode
            )
            if mode == "oas":
                trace.update(info)
        proof = fingerprints(packet) if mode != "matched" else seed
        rebuilt = packet.restore(core)
        if (
            seed["control"] != proof["control"]
            or not torch.isfinite(rebuilt).all()
            or ((target == core) & (rebuilt != core)).any()
            or packet.bytes() * 2 != reference.size(core.numel(), 1, "matched")
        ):
            raise ValueError("Invalid decoded activation packet")
        values.append(rebuilt)
        visits.append(
            dict(depth=depth, bytes=packet.bytes(), source=seed["codes"], **proof, **trace)
        )
    return reference.Decoded(values), dict(shape=list(core.shape), visits=visits)


@torch.no_grad()
def change(parent, moments, grams, mode):
    work = copy.deepcopy(parent)
    dst = {m.layer_idx: m for m in work.modules() if isinstance(m, LoopDeltaDecoder)}
    records = {}
    for name, src in base.bases(parent):
        depth, key = name.split(".")
        mod, row = reencode(src, moments[name], grams, name, mode)
        dst[int(depth)].projections[key] = mod
        records[name] = row
    nbytes = sum(v["bytes"] for r in records.values() for v in r["visits"])
    if (
        len(dst) != 8
        or len(records) != 48
        or len(grams) != 96
        or nbytes != reference.size(reference.DIM, 48, "matched")
        or len(base.bases(work)) != 48
        or any(not isinstance(m, reference.Decoded) for _, m in base.bases(work))
    ):
        raise ValueError("Incomplete projection replacement")
    return work, dict(maps=records, bytes=nbytes, saved=BYTES - nbytes)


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
    base.check_profile(cfg, manifest)
    base.verify_evaluation_files(cfg)
    base.source_identity(path, cfg)
    base.check_space(6)
    train, dev = load_records("train"), load_records("validation")
    sample, plan, flags = base.prepare(train, dev, cfg)
    clean = [r for r, keep in zip(dev, flags, strict=True) if keep]
    if len(clean) != 19 or len(sample) != 32 or plan["tokens"] != 14693:
        raise ValueError("Unexpected internal splits")
    source = base.resolve_source(cfg, "all")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    atomic_json(out / "probe-config.json", cfg)
    teacher, _ = load_teacher(ROOT)
    parent = base.restore(teacher, source)
    train_cache = base.teacher_cache(teacher, sample, cfg["chunk_tokens"], global_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    ref, moments, grams = collect(
        base.bases(parent), plan["tokens"], lambda: base.assess(teacher, parent, train_cache, cfg)
    )
    progress(1, "train", "Loop", ref, {})
    dev_cache = base.teacher_cache(teacher, clean, cfg["chunk_tokens"], global_only=True)
    held = base.assess(teacher, parent, dev_cache, cfg)
    progress(2, "dev", "Loop", held, {})
    results = dict(Loop=dict(train=ref, dev=held, bytes=BYTES, saved=0))
    for j, mode in enumerate(MODES):
        work, storage = change(parent, moments, grams, mode)
        a = base.assess(teacher, work, train_cache, cfg)
        progress(j * 2 + 3, "train", mode, a, storage)
        b = base.assess(teacher, work, dev_cache, cfg)
        progress(j * 2 + 4, "dev", mode, b, storage)
        eligible = (
            storage["saved"] / BYTES >= PLAN["min_saving"]
            and base.pass_gate(ref["scores"], a["scores"])
            and base.pass_gate(held["scores"], b["scores"])
        )
        results[mode] = dict(train=a, dev=b, eligible=eligible, **storage)
        del work
    atomic_json(
        out / "probe-results.json",
        dict(
            gpu=torch.cuda.get_device_name(),
            sample=plan,
            record_ids=[r["record_id"] for r in clean],
            moment_sha256=base.tensor_hash(moments.items()),
            results=results,
            calibration_tokens=plan["tokens"],
            plan=PLAN,
        ),
    )
    emit(
        "probe_complete",
        step=10,
        models=5,
        examples=len(sample) + len(clean),
        eligible=sum(int(results[m]["eligible"]) for m in MODES),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    args = parser.parse_args()
    tracking.start("covariance-probe")
    try:
        run(base.read(args.profile))
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
