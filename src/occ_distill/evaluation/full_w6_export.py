"""Independent W6 control for every full-attention layer of either OCC or the frozen Loop."""

import json
import hashlib

import torch
from torch import nn

from occ_distill.models import full_w6 as q
from occ_distill.evaluation.loader_probe import memory, tensor_hash

SOURCE = 44
NAME = "compiled_tied_w8_full_w6"
AFTER = 5118523680 - q.SAVED
PLAN = hashlib.sha256(
    json.dumps(
        [[list(shape), list(names)] for shape, names in sorted(q.PLAN.items())],
        separators=(",", ":"),
    ).encode()
).hexdigest()
SCHEME = dict(
    signed=6,
    group=64,
    ratios=list(q.RATIOS),
    projections=56,
    count=q.COUNT,
    plan_sha256=PLAN,
    tolerance=0.003,
)


def targets(model):
    """The teacher and student have different layer counts. Canonicalize by depth."""
    blocks = [b for b in model.layers if b.block_type == "full_attention"]
    if (
        model.training
        or len(blocks) != 8
        or len(model.layers) not in (16, 32)
        or any(p.requires_grad for p in model.parameters())
    ):
        raise ValueError("Expected a complete frozen stack")
    for group, block in enumerate(blocks):
        if block is not model.layers[(group + 1) * (len(model.layers) // 8) - 1]:
            raise ValueError("Full attention layer at an unexpected depth")
        for path, shape in q.SHAPES.items():
            module, attribute = path.split(".")
            dest = getattr(block, module)
            linear = getattr(dest, attribute)
            if (
                not isinstance(linear, nn.Linear)
                or linear.bias is not None
                or tuple(linear.weight.shape) != shape
                or linear.weight.dtype != torch.bfloat16
                or not linear.weight.is_cuda
            ):
                raise ValueError("Invalid BF16 projection")
            yield f"{4 * group + 3}.{path}", dest, attribute, linear


@torch.inference_mode()
def install(model, *, verify):
    before = memory(model)
    raw = tensor_hash((name, p.weight) for name, _, _, p in targets(model))
    items = []
    rows = []
    generator = torch.Generator(device="cuda").manual_seed(60658)
    for name, dest, attribute, p in targets(model):
        bank, step = q.encode(p.weight)
        new = q.SixBitLinear(bank, step, fused=True)
        setattr(dest, attribute, new)
        items.extend(((name + ".bank", bank), (name + ".step", step)))
        if verify:
            ref = p.weight.float()
            error = float(
                (q.materialize(bank, step).float() - ref).norm() / ref.norm().clamp_min(1.0e-12)
            )
            if not (0 <= error <= 1):
                raise ValueError("Invalid W6 reconstruction")
            rows.append(
                dict(
                    name=name,
                    shape=list(p.weight.shape),
                    error=error,
                    operators=new.verify(generator),
                )
            )
            del ref
    after = memory(model)
    if len(items) != 112 or before - after != q.SAVED:
        raise ValueError("Incomplete W6 deployment")
    return dict(raw_sha256=raw, weights_sha256=tensor_hash(items), plan_sha256=PLAN), rows


def combined(parent, signature):
    return dict(
        treatment=NAME,
        before=parent["after"],
        after=AFTER,
        saved=q.SAVED,
        parent=parent,
        full_w6=signature,
    )
