"""Optional inference experiment for a *trained* relaxed loop.

Only the shared core changes representation. All learned mixing scalars, fixed
phase offsets and the number, order and width of recurrent states stay intact.
No model is repacked by default. Fit one BF16 scale per group against all three
effective BF16 projections, rather than matching the first visit alone.
"""

from collections import Counter

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models.loop_delta import DEFAULT_SCHEDULE, LoopLinear, LoopDeltaDecoder

RATIOS = (1.0, 0.97, 0.984375, 0.9921875, 1.0078125, 1.015625, 1.03125, 1.0625)


def _joint(source, candidates, relative):
    loss = (source - candidates).square()
    for delta in relative:
        target = (source + delta).bfloat16().float()
        realized = (candidates + delta).bfloat16().float()
        loss = loss + (target - realized).square()
    return loss.sum(1, keepdim=True)


@torch.no_grad()
def fit_core(source, offsets, scales, group, *, joint):
    """Fit a row tile, with the direct INT8 solution among the admissible choices."""
    if source.ndim != 2 or source.shape[1] % group or source.dtype != torch.bfloat16:
        raise ValueError("Expected group-aligned BF16 cores")
    rows, cols = source.shape
    if offsets.shape != (2, rows, cols) or scales.shape != (2, rows, cols // group):
        raise ValueError("Incompatible phase geometry")
    if offsets.dtype != torch.int8 or scales.dtype != torch.bfloat16:
        raise ValueError("Expected the frozen trained offsets")
    base = source.reshape(-1, group).float()
    step = base.abs().amax(1, keepdim=True) / 127
    relative = [
        offsets[i].reshape(-1, group).float() * scales[i].reshape(-1, 1).float() for i in range(2)
    ]
    best = None
    for ratio in RATIOS if joint else RATIOS[:1]:
        scale = (step * ratio).bfloat16().float()
        q = (base / scale.clamp_min(torch.finfo(torch.float32).tiny)).round().clamp(-127, 127)
        if not joint:
            top_q, top_scale = q, scale
            break
        candidate = (q * scale).bfloat16().float()
        loss = _joint(base, candidate, relative)
        if best is None:
            top_q, top_scale, best = q, scale, loss
        else:
            better = loss < best
            top_q = torch.where(better, q, top_q)
            top_scale = torch.where(better, scale, top_scale)
            best = torch.minimum(best, loss)
    return top_q.to(torch.int8).reshape_as(source), top_scale.bfloat16().reshape(rows, -1)


def decode_core(core, step, offsets, scales, group, depth):
    actual = (core.reshape(-1, group).float() * step.reshape(-1, 1).float()).bfloat16()
    if depth:
        delta = (
            offsets[depth - 1].reshape(-1, group).float() * scales[depth - 1].reshape(-1, 1).float()
        )
        actual = (actual.float() + delta).bfloat16()
    return actual.reshape_as(core)


class PackedCore(nn.Module):
    """One integer core shared by all visits. Expand only the requested projection."""

    def __init__(self, source, *, joint=True, fused=False):
        super().__init__()
        if not isinstance(source, LoopLinear) or source.training or source.weight.requires_grad:
            raise ValueError("Repacking requires a frozen inference projection")
        self.group_size = source.group_size
        self.fused = fused
        self.register_buffer("core", torch.empty_like(source.weight, dtype=torch.int8))
        self.register_buffer("step", torch.empty_like(source.scales[0]))
        self.register_buffer("codes", source.codes)
        self.register_buffer("scales", source.scales)
        if (
            source.weight.dtype != torch.bfloat16
            or not torch.isfinite(source.weight).all()
            or not torch.isfinite(source.scales).all()
        ):
            raise ValueError("Expected finite BF16 parameters")
        for i in range(0, source.weight.shape[0], 128):
            rows = slice(i, i + 128)
            q, s = fit_core(
                source.weight[rows],
                source.codes[:, rows],
                source.scales[:, rows],
                self.group_size,
                joint=joint,
            )
            self.core[rows].copy_(q)
            self.step[rows].copy_(s)
        self.eval()

    def effective(self, depth):
        if type(depth) is not int or depth not in DEFAULT_SCHEDULE:
            raise ValueError("Unexpected visit")
        if self.fused and self.core.is_cuda:
            from occ_distill.models.loop_core_kernel import expand

            return expand(self.core, self.step, self.codes, self.scales, self.group_size, depth)
        return decode_core(self.core, self.step, self.codes, self.scales, self.group_size, depth)

    def forward(self, hidden, *, depth):
        if self.training or hidden.requires_grad:
            raise ValueError("Inference only")
        return F.linear(hidden, self.effective(depth))


@torch.no_grad()
def compress(model, *, joint=True, fused=False):
    """For an isolated inference model only, before any prefill or graph capture."""
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Evaluation model required")
    layers = [m for m in model.modules() if isinstance(m, LoopDeltaDecoder)]
    if not layers or any(blk.schedule != DEFAULT_SCHEDULE for blk in layers):
        raise ValueError("Need three visits per loop cell")
    checks = Counter(type(proj) for blk in layers for proj in blk.projections.values())
    if checks != {LoopLinear: len(layers) * 6}:
        raise ValueError("Unexpected loop projection set")
    summary = []
    for block in layers:
        for name, old in list(block.projections.items()):
            new = PackedCore(old, joint=joint, fused=fused)
            one = old.weight.numel()
            summary.append(
                dict(
                    layer=block.layer_idx,
                    name=name,
                    coordinates=one,
                    saved=one - 2 * new.step.numel(),
                )
            )
            block.projections[name] = new
    return summary
