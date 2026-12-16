"""Fused BF16 reconstruction of a common INT8 anchor and one six-bit correction."""

import triton
import triton.language as tl

import torch


@triton.jit
def _read(A, D, S, idx, count: tl.constexpr, depth: tl.constexpr):
    ok = idx < count
    base = tl.load(A + idx, mask=ok, other=0).to(tl.float32)
    scale = tl.load(S + idx // 64, mask=ok, other=0.0).to(tl.float32)
    w = base * scale
    if depth > 0:
        k = idx // 2
        lo = tl.load(D + (depth - 1) * (count // 2) + k, mask=ok, other=0).to(tl.int32)
        hi = tl.load(D + count + k, mask=ok, other=0).to(tl.int32)
        sign = idx & 1
        part = (lo >> (4 * sign)) & 15
        top = (hi >> (4 * (depth - 1) + 2 * sign)) & 3
        residual = (((part | (top << 4)) ^ 32) - 32).to(tl.float32)
        diff = tl.load(S + depth * (count // 64) + idx // 64, mask=ok, other=0.0).to(tl.float32)
        w = w + diff * residual
    return w.to(tl.bfloat16)


@triton.jit
def _expand(A, D, S, Y, count: tl.constexpr, depth: tl.constexpr, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    w = _read(A, D, S, idx, count, depth)
    tl.store(Y + idx, w, mask=idx < count)


@triton.jit
def _decode(
    X,
    A,
    D,
    S,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    depth: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    b = tl.arange(0, BM)
    if M == 1:
        acc = tl.full((BN,), 0.0, tl.float32)
    else:
        acc = tl.full((BM, BN), 0.0, tl.float32)
    for it in range(0, K // BK):
        k = it * BK + tl.arange(0, BK)
        idx = rows[:, None] * K + k[None, :]
        w = _read(A, D, S, idx, N * K, depth)
        if M == 1:
            x = tl.load(X + k).to(tl.float32)
            acc += tl.sum(w.to(tl.float32) * x[None, :], axis=1)
        else:
            x = tl.load(X + b[:, None] * K + k[None, :], mask=b[:, None] < M, other=0.0)
            acc = tl.dot(x, tl.trans(w), acc)
    if M == 1:
        tl.store(Y + rows, acc, mask=rows < N)
    else:
        tl.store(
            Y + b[:, None] * N + rows[None, :], acc, mask=(b[:, None] < M) & (rows[None, :] < N)
        )


def _validate(a, d, s, depth):
    if (
        type(depth) is not int
        or depth not in (0, 1, 2)
        or not a.is_cuda
        or a.ndim != 2
        or a.dtype != torch.int8
        or a.shape[1] % 64
        or not a.numel()
        or d.shape != (3, a.shape[0], a.shape[1] // 2)
        or d.dtype != torch.uint8
        or s.shape != (3, a.shape[0], a.shape[1] // 64)
        or s.dtype != torch.bfloat16
        or any(v.device != a.device or not v.is_contiguous() for v in (a, d, s))
    ):
        raise ValueError("Invalid 8/6/6 storage")


def expand(anchor, delta, steps, depth):
    _validate(anchor, delta, steps, depth)
    y = torch.empty_like(anchor, dtype=torch.bfloat16)
    _expand[(triton.cdiv(anchor.numel(), 1024),)](
        anchor, delta, steps, y, anchor.numel(), depth, 1024, num_warps=4
    )
    return y


def decode(x, anchor, delta, steps, depth):
    _validate(anchor, delta, steps, depth)
    n, k = anchor.shape
    if (
        x.ndim != 3
        or x.shape[1:] != (1, k)
        or x.shape[0] not in (1, 8, 32)
        or x.device != anchor.device
        or x.dtype != torch.bfloat16
    ):
        raise ValueError("Wrong decode geometry")
    m = len(x)
    bn = 4 if m == 1 else 32
    bk = 512 if m == 1 and k % 512 == 0 else 128 if k % 128 == 0 else 64
    out = x.new_empty((m, 1, n))
    _decode[(triton.cdiv(n, bn),)](
        x.contiguous(),
        anchor,
        delta,
        steps,
        out,
        m,
        n,
        k,
        depth,
        max(m, 16),
        bn,
        bk,
        num_warps=4,
        num_stages=2,
    )
    return out
