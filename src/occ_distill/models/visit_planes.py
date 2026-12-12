"""Lossless repacking experiments for the frozen three-visit projections.

Split the codes only once at export. Inference for a given visit need not
read high bits belonging exclusively to other visits. Tensor code here is
a reference for checking layouts, not an accelerated inference path.
"""

from __future__ import annotations

import torch


def _check_planes(low, high, *, signed):
    visits = 2 if signed else 3
    parts = 2 if signed else 4
    if (
        low.dtype != torch.uint8
        or high.dtype != torch.uint8
        or low.device != high.device
        or not low.is_contiguous()
        or not high.is_contiguous()
        or low.ndim != 3
        or low.shape[0] != visits
        or not low.numel()
        or low.shape[-1] % 32
        or high.shape != (parts, low.shape[1], low.shape[2] // parts)
    ):
        raise ValueError("Invalid aligned visit planes")


def _pack(q, bits):
    x = q.to(torch.uint8).unflatten(-1, (-1, 8 // bits))
    out = x[..., 0].clone()
    for i in range(1, 8 // bits):
        out |= x[..., i] << (bits * i)
    return out


def _unpack(plane, bits):
    mask = (1 << bits) - 1
    return torch.stack([(plane >> (i * bits)) & mask for i in range(8 // bits)], -1).flatten(-2)


def split_word(word):
    """Three separate four-bit fields, three sign planes, one common bit."""
    if word.dtype != torch.int16 or word.ndim != 2 or not word.numel() or word.shape[-1] % 64:
        raise ValueError("Expected group-aligned signed words")
    low = torch.stack([_pack((word >> offset) & 15, 4) for offset in (1, 6, 11)])
    high = torch.stack([_pack((word >> offset) & 1, 1) for offset in (5, 10, 15, 0)])
    return low, high


def read_word(low, high, visit):
    _check_planes(low, high, signed=False)
    if type(visit) is not int or visit not in (0, 1, 2):
        raise ValueError("Unknown visit")
    q = _unpack(low[visit], 4) | (_unpack(high[visit], 1) << 4)
    residue = _unpack(high[3], 1).short()
    return (q.short() - 16) * 2 + residue


def restore_word(low, high):
    _check_planes(low, high, signed=False)
    result = _unpack(high[3], 1).short()
    for visit in range(3):
        q = _unpack(low[visit], 4) | (_unpack(high[visit], 1) << 4)
        result |= q.short() << (1 + 5 * visit)
    return result


def split_deltas(delta):
    """Move the two visits' interleaved high pairs into separate streams."""
    if (
        delta.dtype != torch.uint8
        or delta.ndim != 3
        or delta.shape[0] != 3
        or not delta.numel()
        or delta.shape[-1] % 32
    ):
        raise ValueError("Expected group-aligned shared corrections")
    low = delta[:2].clone(memory_format=torch.contiguous_format)
    high = torch.stack([_pack((delta[2] >> shift) & 15, 4) for shift in (0, 4)])
    return low, high


def read_delta(low, high, visit):
    _check_planes(low, high, signed=True)
    if type(visit) is not int or visit not in (1, 2):
        raise ValueError("Only second and third visits use corrections")
    q = _unpack(low[visit - 1], 4) | (_unpack(high[visit - 1], 2) << 4)
    return (q ^ 32).to(torch.int8) - 32


def restore_deltas(low, high):
    _check_planes(low, high, signed=True)
    top = _unpack(high[0], 4) | (_unpack(high[1], 4) << 4)
    return torch.cat((low, top.unsqueeze(0)), 0)
