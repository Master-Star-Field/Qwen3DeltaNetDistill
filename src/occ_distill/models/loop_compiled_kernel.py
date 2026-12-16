"""Temporary BF16 expansion of one precomposed projection during prefill."""

import triton
import triton.language as tl

import torch


@triton.jit
def _expand(Q, S, Y, count, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < count
    q = tl.load(Q + idx, mask=valid, other=0).to(tl.float32)
    scale = tl.load(S + idx // 64, mask=valid, other=0.0).to(tl.float32)
    tl.store(Y + idx, (q * scale).to(tl.bfloat16), mask=valid)


def expand(code, step):
    if (
        code.dtype != torch.int8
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
    _expand[(triton.cdiv(code.numel(), 1024),)](code, step, target, code.numel(), BLOCK=1024)
    return target
