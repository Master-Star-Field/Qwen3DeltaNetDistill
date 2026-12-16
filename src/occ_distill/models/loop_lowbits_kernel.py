"""Temporary BF16 expansion of one projection with INT16 shared-residue codes during prefill."""

import triton
import triton.language as tl

import torch


@triton.jit
def _expand(Q, S, Y, count, VISIT: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < count
    word = tl.load(Q + idx, mask=valid, other=0).to(tl.int32)
    hi = (word >> (1 + 5 * VISIT)) & 31
    q = ((hi - 16) * 2 + (word & 1)).to(tl.float32)
    scale = tl.load(S + idx // 64, mask=valid, other=0.0).to(tl.float32)
    tl.store(Y + idx, (q * scale).to(tl.bfloat16), mask=valid)


def expand(code, step, depth):
    if (
        type(depth) is not int
        or depth not in (0, 1, 2)
        or code.dtype != torch.int16
        or step.dtype != torch.bfloat16
        or not code.is_contiguous()
        or not step.is_contiguous()
        or not code.is_cuda
        or step.device != code.device
        or code.ndim != 2
        or code.shape[1] % 64
        or step.shape != (code.shape[0], code.shape[1] // 64)
    ):
        raise ValueError("Invalid packed shape")
    target = torch.empty_like(code, dtype=torch.bfloat16)
    _expand[(triton.cdiv(code.numel(), 1024),)](code, step, target, code.numel(), depth, BLOCK=1024)
    return target
