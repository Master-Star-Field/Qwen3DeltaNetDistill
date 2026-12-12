"""Gather and dequantize just the requested vocabulary rows, suitable for CUDA graphs."""

import triton
import triton.language as tl

import torch


@triton.jit
def _lookup(IDS, CODES, STEPS, Y, V: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    pos = tl.program_id(0)
    tok = tl.load(IDS + pos)
    i = tl.program_id(1) * B + tl.arange(0, B)
    valid_id = (tok >= 0) & (tok < V)
    tok = tl.where(valid_id, tok, 0)
    ok = i < K
    q = tl.load(CODES + tok * K + i, mask=ok, other=0).to(tl.float32)
    scale = tl.load(STEPS + tok * (K // 64) + i // 64, mask=ok, other=0.0).to(tl.float32)
    tl.store(Y + pos * K + i, (q * scale).to(tl.bfloat16), mask=ok)


def lookup(ids, bank, step):
    if (
        not ids.is_cuda
        or ids.ndim != 1
        or ids.dtype not in (torch.int32, torch.int64)
        or not ids.is_contiguous()
        or not bank.is_contiguous()
        or not step.is_contiguous()
        or ids.device != bank.device
        or step.device != ids.device
        or bank.dtype != torch.int8
        or step.dtype != torch.bfloat16
        or bank.ndim != 2
        or bank.shape[1] % 64
        or step.shape != (bank.shape[0], bank.shape[1] // 64)
    ):
        raise ValueError("Invalid CUDA vocabulary table")
    torch._assert_async(((ids >= 0) & (ids < bank.shape[0])).all(), "Out-of-bounds token id")
    out = step.new_empty((ids.numel(), bank.shape[1]))
    _lookup[(ids.numel(), triton.cdiv(bank.shape[1], 512))](
        ids, bank, step, out, bank.shape[0], bank.shape[1], 512, num_warps=4
    )
    return out
