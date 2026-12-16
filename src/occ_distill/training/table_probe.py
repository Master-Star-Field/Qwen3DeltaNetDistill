"""Network-level control of adaptive four-bit depth offsets on #40's internal data."""

import copy
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from occ_distill.models import visit_tables as tables
from occ_distill.runtime import tracking
from occ_distill.training import tie_probe as base
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.models.loop_delta import LoopDeltaDecoder
from occ_distill.evaluation.fold_bounds import recode

MODES = ("max4", "max6", "uniform", *tables.MODES)
PLAN = dict(
    modes=list(MODES),
    group=64,
    centers=16,
    codebooks=2,
    seed=70,
    visits=[1, 2],
    sample_groups=4096,
    iterations=4,
    refinements=2,
    min_saving=0.45,
)
DIM = 901775360
BYTES = DIM * 2 + DIM // 64 * 4


def validate(cfg):
    base.validate(cfg)
    if (
        cfg["tables"] != PLAN
        or tables.ITERATIONS != PLAN["iterations"]
        or tables.SAMPLES != PLAN["sample_groups"]
        or tables.LEVELS != 16
        or tables.GROUP != 64
        or len(MODES) != 6
    ):
        raise ValueError("Changed correction comparison")


class Decoded(nn.Module):
    """Eager BF16 reference. Not used for measuring speed or peak memory."""

    def __init__(self, values):
        super().__init__()
        if (
            len(values) != 3
            or len({t.shape for t in values}) != 1
            or any(t.dtype != torch.bfloat16 for t in values)
        ):
            raise ValueError("Expected three BF16 visit weights")
        for idx, t in enumerate(values):
            self.register_buffer(f"w{idx}", t)
        self.eval()

    def forward(self, x, *, depth):
        if self.training or type(depth) is not int or depth not in (0, 1, 2):
            raise ValueError("Unexpected visit or training mode")
        return F.linear(x, getattr(self, f"w{depth}"))


def size(coords, maps, mode):
    if not coords or coords % 512 or not maps or mode not in MODES:
        raise ValueError("Unknown offset dimensions or method")
    if mode in tables.MODES:
        return coords + coords // 256 + coords // 16 + maps * 128
    return coords * (3 if mode == "max6" else 2) // 2 + coords // 16


@torch.no_grad()
def reencode(src, imp, mode):
    if mode not in MODES:
        raise ValueError("Unknown method")
    core = src.effective(0)
    if imp.shape != (3, core.shape[1]) or not torch.isfinite(imp).all() or (imp < 0).any():
        raise ValueError("Need three energy profiles")
    values = [core]
    observed = 0
    count = 0
    error = 0.0
    total = 0.0
    for depth in (1, 2):
        target = src.effective(depth)
        if mode in ("max4", "max6"):
            restored = recode(core, target, int(mode[-1]))
        elif mode == "uniform":
            restored = tables.uniform(core, target, imp[depth])
        else:
            energy = (
                imp[depth]
                if mode == "matched"
                else imp[0]
                if mode == "first"
                else torch.ones_like(imp[0])
            )
            pack = tables.encode(core, target, energy)
            observed += pack.bytes()
            count += int(tables.selectors(pack.index).sum())
            restored = pack.restore(core)
            del pack
        if not torch.isfinite(restored).all() or ((target == core) & (core != restored)).any():
            raise ValueError("Invalid shared correction")
        values.append(restored)
        error += float(
            ((restored.float() - target.float()).square() * imp[depth]).sum(dtype=torch.float64)
        )
        total += float((target.float().square() * imp[depth]).sum(dtype=torch.float64))
    expected = size(core.numel(), 1, mode)
    if total <= 0 or (mode in tables.MODES and observed != expected):
        raise ValueError("Mismatched representation or energy")
    return Decoded(values), dict(
        shape=list(core.shape),
        error=error,
        total=total,
        second=count,
        bytes=expected,
        packed_bytes=observed,
    )


@torch.no_grad()
def change(parent, moments, mode):
    work = copy.deepcopy(parent)
    dst = {
        block.layer_idx: block for block in work.modules() if isinstance(block, LoopDeltaDecoder)
    }
    records = {}
    for name, src in base.bases(parent):
        depth, key = name.split(".")
        mod, record = reencode(src, moments[name], mode)
        dst[int(depth)].projections[key] = mod
        records[name] = record
    total = sum(x["bytes"] for x in records.values())
    if (
        len(dst) != 8
        or len(records) != 48
        or len(base.bases(work)) != 48
        or total != size(DIM, 48, mode)
        or any(not isinstance(m, Decoded) for _, m in base.bases(work))
    ):
        raise ValueError("Unexpected offset scope")
    return work, dict(maps=records, bytes=total, saved=BYTES - total)


def progress(step, phase, name, values, storage):
    emit(
        "probe_progress",
        step=step,
        phase=phase,
        model=name,
        saved_mib=storage.get("saved", 0) / 2**20,
        offset_mib=storage.get("bytes", BYTES) / 2**20,
        **values["scores"],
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
    ref, moments = base.calibration(
        base.bases(parent), plan["tokens"], lambda: base.assess(teacher, parent, train_cache, cfg)
    )
    progress(1, "train", "Loop", ref, {})
    dev_cache = base.teacher_cache(teacher, clean, cfg["chunk_tokens"], global_only=True)
    held = base.assess(teacher, parent, dev_cache, cfg)
    progress(2, "dev", "Loop", held, {})
    results = dict(Loop=dict(train=ref, dev=held, bytes=BYTES, saved=0))
    for j, mode in enumerate(MODES):
        work, storage = change(parent, moments, mode)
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
        ),
    )
    emit(
        "probe_complete",
        step=14,
        models=7,
        examples=len(sample) + len(clean),
        eligible=sum(int(results[m]["eligible"]) for m in MODES),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    args = parser.parse_args()
    tracking.start("table-probe")
    try:
        run(base.read(args.profile))
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
