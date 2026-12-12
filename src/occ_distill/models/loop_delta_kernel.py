"""Materialize one BF16 projection at a time. Never cache expanded depth weights."""

import triton
import triton.language as tl

import torch


@triton.jit
def _expand(
    core,
    codes,
    scales,
    destination,
    count,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < count
    base = tl.load(core + index, mask=valid, other=0.0).to(tl.float32)
    code = tl.load(codes + index, mask=valid, other=0).to(tl.float32)
    scale = tl.load(scales + index // GROUP, mask=valid, other=0.0).to(tl.float32)
    tl.store(destination + index, base + code * scale, mask=valid)


def expand(core, codes, scales, group):
    if not all(t.is_contiguous() for t in (core, codes, scales)):
        raise ValueError("Packed projection tensors must be contiguous")
    output = torch.empty_like(core)
    size = core.numel()
    _expand[(triton.cdiv(size, 1024),)](core, codes, scales, output, size, GROUP=group, BLOCK=1024)
    return output
