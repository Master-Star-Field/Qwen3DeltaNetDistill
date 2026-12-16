"""Requantize a trained depth loop without replacing its common matrix by private banks.

One INT8 core per projection and two signed six-bit differences. Select each core
code against all three visits at once. The common source coefficients remain tied.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models.loop_delta import LoopLinear
from occ_distill.models.tied_vocab import fit
from occ_distill.models.loop_lowbits import sensitivity

GROUP = 64
CANDIDATES = (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5, -6, 6)
SCALES = (1.0, 0.98, 0.96, 0.93, 0.9, 1.03)


def pack6(q):
    """Two low nibbles per byte per phase. Four high pairs per shared byte."""
    if q.ndim != 3 or q.shape[0] != 2 or q.shape[-1] % 2 or q.dtype != torch.int8:
        raise ValueError("Two aligned six-bit maps expected")
    if not q.numel() or q.min() < -31 or q.max() > 31:
        raise ValueError("Outside symmetric six-bit range")
    y = (q.to(torch.uint8) & 63).reshape(2, q.shape[1], -1, 2)
    lo = (y[..., 0] & 15) | ((y[..., 1] & 15) << 4)
    hi = (y[..., 0] >> 4) | ((y[..., 1] >> 4) << 2)
    return torch.cat((lo, (hi[0] | (hi[1] << 4)).unsqueeze(0)), 0)


def unpack6(data, depth):
    if (
        type(depth) is not int
        or depth not in (1, 2)
        or data.ndim != 3
        or data.shape[0] != 3
        or data.dtype != torch.uint8
    ):
        raise ValueError("Invalid six-bit visit or storage")
    lo = data[depth - 1]
    hi = data[2] >> (4 * (depth - 1))
    even = (lo & 15) | ((hi & 3) << 4)
    odd = (lo >> 4) | (((hi >> 2) & 3) << 4)
    u = torch.stack((even, odd), -1).flatten(1)
    return (u ^ 32).to(torch.int8) - 32


def _specialize(target, base, tie, step):
    q = ((target - base) / step.clamp_min(torch.finfo(torch.float32).tiny)).round().clamp(-31, 31)
    return q.masked_fill(tie, 0)


@torch.no_grad()
def solve(core, codes, scales, importance, *, joint=True):
    """Optimize tied quantization against all three visit-specific BF16 targets.

    First fix scales by absmax followed by local search. Choose the integer anchor
    at each coordinate within six levels of ordinary rounding. For each proposal
    refit the differences, preserving zero offsets. Compare after BF16 rounding.
    """
    if core.ndim != 2 or core.dtype != torch.bfloat16 or not core.numel() or core.shape[1] % GROUP:
        raise ValueError("Expected complete BF16 groups")
    n, k = core.shape
    if (
        codes.dtype != torch.int8
        or tuple(codes.shape) != (2, n, k)
        or tuple(scales.shape) != (2, n, k // GROUP)
        or scales.dtype != core.dtype
        or importance.shape != (3, k)
        or importance.dtype != torch.float32
    ):
        raise ValueError("Invalid correction geometry")
    if (
        not torch.isfinite(core).all()
        or not torch.isfinite(scales).all()
        or (scales < 0).any()
        or not torch.isfinite(importance).all()
        or (importance <= 0).any()
    ):
        raise ValueError("Nonfinite or invalid projection")
    q0, s0 = fit(core)
    init = q0.reshape(1, n, -1, GROUP).float()
    s0 = s0[None, :, :, None].float()
    w0 = core.reshape(1, n, -1, GROUP).float()
    raw = codes.reshape(2, n, -1, GROUP)
    tie = raw == 0
    target = (w0 + raw.float() * scales[..., None].float()).bfloat16().float()
    weight = importance.reshape(3, 1, -1, GROUP)
    radius = (target - w0).abs().amax(-1, keepdim=True) / 31
    best = None
    for ratio in SCALES:
        s = (radius * ratio).bfloat16().float()
        u = _specialize(target, init * s0, tie, s)
        err = ((init * s0 + u * s).bfloat16().float() - target).square()
        loss = (err * weight[1:]).sum(-1, keepdim=True)
        if best is None:
            sd, best = s, loss
        else:
            sd = torch.where(loss < best, s, sd)
            best = torch.minimum(loss, best)
    best = None
    for shift in CANDIDATES if joint else CANDIDATES[:1]:
        q = (init + shift).clamp(-127, 127)
        base = q * s0
        residual = _specialize(target, base, tie, sd)
        err0 = (base.bfloat16().float() - w0).square()
        err12 = ((base + residual * sd).bfloat16().float() - target).square()
        loss = err0 * weight[:1] + (err12 * weight[1:]).sum(0, keepdim=True)
        if best is None:
            anchor, delta, best = q, residual, loss
        else:
            win = loss < best
            anchor = torch.where(win, q, anchor)
            delta = torch.where(win, residual, delta)
            best = torch.minimum(loss, best)
    core8 = anchor.view(n, k).to(torch.int8)
    delta6 = pack6(delta.reshape(2, n, k).to(torch.int8))
    steps = torch.cat((s0, sd), 0).squeeze(-1).bfloat16()
    if not torch.isfinite(steps).all():
        raise ValueError("Invalid output scales")
    return core8, delta6, steps


def expand_reference(anchor, delta, steps, depth):
    if type(depth) is not int or depth not in (0, 1, 2):
        raise ValueError("Invalid visit")
    x = anchor.reshape(-1, GROUP).float() * steps[0].reshape(-1, 1).float()
    if depth:
        x = (
            x
            + unpack6(delta, depth).reshape(-1, GROUP).float() * steps[depth].reshape(-1, 1).float()
        )
    return x.bfloat16().view_as(anchor)


class SharedProjection(nn.Module):
    """One integer anchor remains live in all three forward calls."""

    def __init__(self, source, moments, *, joint=True, fused=False):
        super().__init__()
        if (
            not isinstance(source, LoopLinear)
            or source.training
            or source.weight.requires_grad
            or source.weight.dtype != torch.bfloat16
            or source.group_size != GROUP
            or (fused and not source.weight.is_cuda)
        ):
            raise ValueError("Frozen Loop projection required")
        n, k = source.weight.shape
        self.fused = fused
        self.register_buffer("anchor", source.codes.new_empty(n, k))
        self.register_buffer("delta", source.codes.new_empty(3, n, k // 2, dtype=torch.uint8))
        self.register_buffer("steps", source.scales.new_empty(3, n, k // GROUP))
        importance = sensitivity(moments.to(source.weight.device), "joint")
        for start in range(0, n, 128):
            r = slice(start, start + 128)
            a, d, s = solve(
                source.weight[r], source.codes[:, r], source.scales[:, r], importance, joint=joint
            )
            self.anchor[r].copy_(a)
            self.delta[:, r].copy_(d)
            self.steps[:, r].copy_(s)
        for depth in (1, 2):
            expected = source.codes[depth - 1] == 0
            if (expected & (unpack6(self.delta, depth) != 0)).any():
                raise ValueError("Changed a zero residual")
        self.eval()

    def effective(self, depth):
        if type(depth) is not int or depth not in (0, 1, 2):
            raise ValueError("Invalid visit")
        if self.fused:
            from occ_distill.models.shared_corrections_kernel import expand

            return expand(self.anchor, self.delta, self.steps, depth)
        return expand_reference(self.anchor, self.delta, self.steps, depth)

    def forward(self, hidden, *, depth):
        if self.training or hidden.requires_grad:
            raise ValueError("Inference only")
        if (
            self.fused
            and hidden.ndim == 3
            and hidden.shape[1] == 1
            and hidden.shape[0] in (1, 8, 32)
        ):
            from occ_distill.models.shared_corrections_kernel import decode

            return decode(hidden, self.anchor, self.delta, self.steps, depth)
        return F.linear(hidden, self.effective(depth))
