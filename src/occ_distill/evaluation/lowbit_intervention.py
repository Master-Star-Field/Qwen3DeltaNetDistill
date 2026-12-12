"""Audit one frozen export on disjoint train-only prefixes, then time it unchanged."""

import gc
import math

import torch

from occ_distill.runtime.io import sha256
from occ_distill.models.loop_delta import LoopLinear, LoopDeltaDecoder
from occ_distill.models.loop_lowbits import ResidueProjection, materialize, sensitivity
from occ_distill.evaluation.loader_probe import memory, tensor_hash
from occ_distill.evaluation.paired_reasoning import read
from occ_distill.evaluation.core_intervention import LAYER_IDS, COORDINATES, bases, offset_digest
from occ_distill.evaluation.lowbit_calibration import FILE, SPEC
from occ_distill.evaluation.compiled_intervention import BATCHES, calibrate, verify_layout

SAVED = COORDINATES * 130 // 64


def distortion(source, joint, fit, check, *, fused=True):
    """Report exact squared error and two diagonal estimates, neither used for selection."""
    weight = sensitivity(fit, "joint")
    norms = (torch.ones_like(fit), weight, check)
    values = {}
    for name in ("joint", "first", "uniform", "absmax"):
        candidate = (
            joint
            if name == "joint"
            else ResidueProjection(
                source,
                fit,
                mode="joint" if name == "absmax" else name,
                search=name != "absmax",
                fused=fused,
            )
        )
        visits = []
        for d in range(3):
            target = source.effective(d).float()
            gpu = candidate.effective(d)
            ref = materialize(candidate.word, candidate.step, d)
            if not torch.equal(gpu, ref):
                raise ValueError("Triton expansion differs from BF16 reference")
            square = (target - gpu.float()).square()
            errors = [(square * w[d]).sum(dtype=torch.float64).item() for w in norms]
            energy = [(target.square() * w[d]).sum(dtype=torch.float64).item() for w in norms]
            if not math.isfinite(sum(errors) + sum(energy)) or min(energy) <= 0:
                raise ValueError("Invalid projection energy")
            visits.append(dict(error=errors, energy=energy))
        values[name] = visits

    def objective(name):
        return sum(t["error"][1] for t in values[name])

    if objective("joint") > 1.00001 * objective("absmax"):
        raise ValueError("Regression against direct absmax")
    return values


def locked(cfg, data, names, *, design=SPEC):
    if (
        data["design"] != design
        or data["parent"] != cfg["models"]["Loop"]["training.pt"]
        or len(data["records"]) != 2
    ):
        raise ValueError("Unpinned input")
    for idx, record in enumerate(data["records"]):
        if (
            record["tokens"] != SPEC["tokens"][idx]
            or record["episodes"] != SPEC["episodes"]
            or record["ids_sha256"] != SPEC["ids_sha256"][idx]
            or set(record["moments"]) != set(names)
        ):
            raise ValueError("Invalid calibration split")


@torch.no_grad()
def export_residues(model, *, cfg, layout=None):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Evaluation only")
    blocks = [b for b in model.modules() if isinstance(b, LoopDeltaDecoder)]
    active = cfg["active_groups"]
    if (
        active not in [[x // 4 for x in LAYER_IDS], list(range(8))]
        or [b.layer_idx for b in blocks] != [g * 4 for g in active]
        or any(tuple(b.schedule) != (0, 1, 2) for b in blocks)
        or len(bases(model)) != len(blocks) * 6
        or any(not isinstance(p, LoopLinear) for _, p in bases(model))
    ):
        raise ValueError("Wrong loop parent")
    stats = read(FILE)
    locked(cfg, stats, [name for name, _ in bases(model)])
    before = memory(model)
    offsets = offset_digest(model)
    rows = []
    for block in blocks:
        for name, old in list(block.projections.items()):
            key = f"{block.layer_idx}.{name}"
            fit, check = (
                torch.tensor(r["moments"][key], device=old.weight.device, dtype=torch.float32)
                for r in stats["records"]
            )
            if fit.shape != check.shape:
                raise ValueError("Split shapes differ")
            sensitivity(check, "joint")
            new = ResidueProjection(old, fit, fused=True)
            record = dict(layer=block.layer_idx, name=name, coordinates=old.weight.numel())
            if layout is None:
                record["distortion"] = distortion(old, new, fit, check)
            rows.append(record)
            block.projections[name] = new
    del old
    gc.collect()
    torch.cuda.synchronize()
    after = memory(model)
    if (
        before - after != SAVED * len(active) // 4
        or sum(r["coordinates"] for r in rows) != COORDINATES * len(active) // 4
    ):
        raise ValueError("Unexpected export storage")
    screen = []
    if layout is None:
        screen = calibrate(model)
        layout = [{"key": e["key"], "selected": e["selected"]} for e in screen]
    plan = verify_layout(layout, {tuple(p.word.shape) for _, p in bases(model)})
    for _, p in bases(model):
        n, k = p.word.shape
        p.install({b: plan[(b, n, k, 64)] for b in BATCHES})
    digest = tensor_hash(
        (f"{name}.{key}", getattr(p, key)) for name, p in bases(model) for key in ("word", "step")
    )
    return dict(
        treatment="joint_lowbits",
        before=before,
        after=after,
        saved=before - after,
        offsets_sha256=offsets,
        core_sha256=digest,
        rows=rows,
        layout=layout,
        screen=screen,
        calibration_sha256=sha256(FILE),
    )
