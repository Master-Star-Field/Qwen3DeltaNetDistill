"""Causal three-visit INT8/6/6 export, replayed unchanged on quality and timing suites."""

import gc
import math

import torch
import torch.nn.functional as F

from occ_distill.runtime.io import sha256
from occ_distill.models.loop_delta import LoopLinear, LoopDeltaDecoder
from occ_distill.models.loop_lowbits import sensitivity
from occ_distill.evaluation.loader_probe import memory, tensor_hash
from occ_distill.models.shared_corrections import SharedProjection, expand_reference
from occ_distill.evaluation.paired_reasoning import read
from occ_distill.evaluation.core_intervention import COORDINATES, bases, offset_digest
from occ_distill.evaluation.lowbit_calibration import FILE, SPEC
from occ_distill.evaluation.lowbit_intervention import locked

SOURCE = "5e79f84c1cf526f2e80cc98f22e0c58c491a847090de390448bb85257c5817cb"
DESIGN = dict(SPEC, common_bits=8, correction_bits=[6, 6], layout="paired_nibbles", search_radius=6)
SAVED = 2 * COORDINATES * (260 - 166) // 64
TARGET = 6664313120 - SAVED


def validate_shared(cfg):
    if (
        cfg.get("compression") != {"Packed": "shared_866"}
        or cfg.get("calibration") != DESIGN
        or cfg["manifest_sha256"] != DESIGN["manifest"]
        or DESIGN["manifest"] not in cfg["inputs"].values()
        or cfg["active_groups"] != list(range(8))
        or cfg["models"]["Loop"]["training.pt"] != SOURCE
        or cfg["models"]["Loop"]["folder"] != "annekov_sid_noise_test_26/checkpoints/candidate-256"
        or cfg["models"]["Packed"] != cfg["models"]["Loop"]
        or list(cfg["models"]) != ["OCC", "Loop", "Packed"]
        or any(k in cfg for k in ("vocabulary", "prefix_study", "decode_plan", "exam", "placement"))
    ):
        raise ValueError("Invalid shared correction profile")


@torch.inference_mode()
def measure_error(original, new, fit, hold, rng):
    fixed = SharedProjection(original, fit, joint=False, fused=True)
    by_feature = sensitivity(fit, "joint")
    result = []
    checks = []
    for depth in range(3):
        w = original.effective(depth).float()
        a = new.effective(depth)
        reference = expand_reference(new.anchor, new.delta, new.steps, depth)
        if not torch.equal(a, reference):
            raise ValueError("Expansion changed BF16 weights")
        y = fixed.effective(depth)
        options = (torch.ones_like(fit[depth]), by_feature[depth], hold[depth])
        values = dict()
        for key, diff in [("energy", w), ("joint", w - a.float()), ("fixed", w - y.float())]:
            values[key] = [(diff.square() * m).sum(dtype=torch.float64).item() for m in options]
        if min(values["energy"]) <= 0 or not math.isfinite(sum(sum(v) for v in values.values())):
            raise ValueError("Invalid input profile")
        result.append(values)
        for size in (1, 8, 32):
            x = torch.randn(size, 1, w.shape[1], device=w.device, dtype=a.dtype, generator=rng)
            z = new(x, depth=depth)
            baseline = F.linear(x, a)
            relative = (
                (z.float() - baseline.float()).norm() / baseline.float().norm().clamp_min(1.0e-12)
            ).item()
            if not math.isfinite(relative) or relative > 0.003:
                raise ValueError("Incorrect fused 8/6/6 projection")
            checks.append(dict(depth=depth, batch=size, error=relative))
    if sum(r["joint"][1] for r in result) > 1.00001 * sum(r["fixed"][1] for r in result):
        raise ValueError("Joint rounding regressed on the calibration objective")
    return dict(distortion=result, checks=checks)


@torch.inference_mode()
def export_shared(model, cfg, *, details):
    validate_shared(cfg)
    blocks = [b for b in model.modules() if isinstance(b, LoopDeltaDecoder)]
    if (
        model.training
        or any(p.requires_grad for p in model.parameters())
        or [b.layer_idx for b in blocks] != list(range(0, 32, 4))
        or any(tuple(b.schedule) != (0, 1, 2) for b in blocks)
        or len(bases(model)) != 48
        or any(not isinstance(p, LoopLinear) for _, p in bases(model))
    ):
        raise ValueError("Require the original eight frozen loops")
    data = read(FILE)
    if data["design"] != DESIGN:
        raise ValueError("Different calibration")
    locked(cfg, data, [name for name, _ in bases(model)], design=DESIGN)
    before = memory(model)
    offsets = offset_digest(model)
    rng = torch.Generator(device="cuda").manual_seed(60606)
    rows = []
    for block in blocks:
        for name, old in list(block.projections.items()):
            key = f"{block.layer_idx}.{name}"
            fit, hold = [
                torch.tensor(r["moments"][key], device=old.weight.device, dtype=torch.float32)
                for r in data["records"]
            ]
            if fit.shape != hold.shape:
                raise ValueError("Incompatible input statistics")
            sensitivity(hold, "joint")
            new = SharedProjection(old, fit, fused=True)
            out = dict(layer=block.layer_idx, name=name, coordinates=old.weight.numel())
            if details:
                out.update(measure_error(old, new, fit, hold, rng))
            rows.append(out)
            block.projections[name] = new
    del old
    gc.collect()
    torch.cuda.synchronize()
    after = memory(model)
    if (
        before - after != SAVED
        or after != TARGET
        or sum(x["coordinates"] for x in rows) != 2 * COORDINATES
    ):
        raise ValueError("8/6/6 storage mismatch")
    digest = tensor_hash(
        (f"{name}.{tag}", getattr(m, tag))
        for name, m in bases(model)
        for tag in ("anchor", "delta", "steps")
    )
    return dict(
        treatment="shared_866",
        before=before,
        after=after,
        saved=before - after,
        core_sha256=digest,
        offsets_sha256=offsets,
        calibration_sha256=sha256(FILE),
        rows=rows,
    )
