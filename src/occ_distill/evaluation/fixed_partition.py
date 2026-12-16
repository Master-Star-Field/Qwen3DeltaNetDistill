"""Replay a frozen H100 plan independent of all benchmark prompts and scores.

Only the two offset-bearing visits change matrix multiplication schedules.
A normal module remains opt-out. Reconfiguring normal decode clears the plan.
"""

import json
import hashlib

import torch

from occ_distill.models.loop_delta import LoopLinear, LoopDeltaDecoder
from occ_distill.models.loop_partition import permitted
from occ_distill.evaluation.loader_probe import memory, tensor_hash
from occ_distill.evaluation.core_intervention import COORDINATES, bases, offset_digest

PROFILE = "efe68142f90805dd2b5986dc4a7f61f6ba915e0cc609316584c9939861523e67"
DIGEST = "894f38af30e2dab59dca257e1cfe82f6f13028d41690c846d683b79f63ff696c"
SHAPES = {(8192, 2560), (4096, 2560), (2560, 4096), (9216, 2560), (2560, 9216)}
BATCHES = (1, 8, 32)


def validate_plan(spec):
    if not isinstance(spec, dict) or set(spec) != {"digest", "layout", "profile_sha256"}:
        raise ValueError("Malformed frozen projection plan")
    digest = hashlib.sha256(
        json.dumps(spec["layout"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if digest != DIGEST or spec["digest"] != digest or spec["profile_sha256"] != PROFILE:
        raise ValueError("Unapproved H100 projection plan")
    plan = {}
    for entry in spec["layout"]:
        key = tuple(entry["key"])
        name = entry["selected"]
        if key in plan or not permitted(*key, name) or name in ("native", "legacy"):
            raise ValueError("Invalid kernel layout")
        plan[key] = name
    if set(plan) != {(b, n, k, 64) for b in BATCHES for n, k in SHAPES}:
        raise ValueError("Incomplete kernel layout")
    return plan


@torch.no_grad()
def install(model, active, spec):
    """Attach the immutable configuration to this model, independent of other engines."""
    plan = validate_plan(spec)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Evaluation only")
    blocks = [b for b in model.modules() if isinstance(b, LoopDeltaDecoder)]
    projections = bases(model)
    if (
        active not in [[3, 4, 6, 7], list(range(8))]
        or [b.layer_idx for b in blocks] != [g * 4 for g in active]
        or any(tuple(b.schedule) != (0, 1, 2) for b in blocks)
        or len(projections) != 6 * len(active)
        or any(not isinstance(p, LoopLinear) for _, p in projections)
    ):
        raise ValueError("Wrong loop parent")
    if (
        {tuple(p.weight.shape) for _, p in projections} != SHAPES
        or sum(p.weight.numel() for _, p in projections) != COORDINATES * len(active) // 4
        or any(
            p.group_size != 64
            or p.weight.dtype != torch.bfloat16
            or not p.weight.is_cuda
            or p.decode_batches
            or p.decode_layout is not None
            for _, p in projections
        )
    ):
        raise ValueError("Unexpected projection setup")
    before = memory(model)
    weights = tensor_hash((name, p.weight) for name, p in projections)
    offsets = offset_digest(model)
    rows = []
    for name, p in projections:
        n, k = p.weight.shape
        p.decode_layout = {b: plan[b, n, k, 64] for b in BATCHES}
        p.decode_batches = BATCHES
        rows.append(dict(name=name, shape=[n, k], applied=[p.decode_layout[b] for b in BATCHES]))
    after = memory(model)
    if before != after:
        raise ValueError("Fixed plan changed storage")
    return dict(
        treatment="partitioned_bf16",
        before=before,
        after=after,
        saved=0,
        offsets_sha256=offsets,
        core_sha256=weights,
        profile_sha256=PROFILE,
        plan_sha256=DIGEST,
        layout=spec["layout"],
        rows=rows,
    )
