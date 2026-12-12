"""Fuse the two explicit BF16 roundings used by the INT8 shared-core reference."""

import triton
import triton.language as tl

import torch


@triton.jit
def _expand(
    core,
    step,
    offset,
    scales,
    out,
    count,
    GROUP: tl.constexpr,
    HAS_DELTA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < count
    q = tl.load(core + idx, mask=valid, other=0).to(tl.float32)
    s = tl.load(step + idx // GROUP, mask=valid, other=0.0).to(tl.float32)
    first = (q * s).to(tl.bfloat16)
    if HAS_DELTA:
        r = tl.load(offset + idx, mask=valid, other=0).to(tl.float32)
        d = tl.load(scales + idx // GROUP, mask=valid, other=0.0).to(tl.float32)
        first = (first.to(tl.float32) + r * d).to(tl.bfloat16)
    tl.store(out + idx, first, mask=valid)


def expand(core, step, offsets, scales, group, depth):
    if not all(
        t.is_contiguous() and t.device == core.device for t in (core, step, offsets, scales)
    ):
        raise ValueError("Need contiguous buffers on the same GPU")
    out = torch.empty_like(core, dtype=torch.bfloat16)
    n = out.numel()
    i = max(0, depth - 1)
    _expand[(triton.cdiv(n, 1024),)](
        core, step, offsets[i], scales[i], out, n, GROUP=group, HAS_DELTA=depth > 0, BLOCK=1024
    )
    return out
