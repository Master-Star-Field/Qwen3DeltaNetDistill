"""Opt-in split-K decoder for the unchanged INT8 + two INT6 buffers.

Load packed correction pairs once and broadcast each scale over its own
64-element group. Spill only small FP32 partial sums, never expanded weights.
"""

import triton
import triton.language as tl

import torch

from occ_distill.models.loop_partition import layouts, permitted
from occ_distill.models.loop_partition_kernel import _combine, launch_compiled
from occ_distill.models.shared_corrections_kernel import _validate


@triton.jit
def _read_pairs(
    A,
    D,
    S,
    rows,
    base,
    N: tl.constexpr,
    K: tl.constexpr,
    DEPTH: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    cols = base + tl.arange(0, BK)
    off = rows[:, None] * K + cols[None, :]
    scale_cols = base // 64 + tl.arange(0, BK // 64)
    g = rows[:, None] * (K // 64) + scale_cols[None, :]
    ok = (rows[:, None] < N) & (scale_cols[None, :] < K // 64)
    sc0 = tl.load(S + g, mask=ok, other=0.0).to(tl.float32)
    anchor = tl.load(A + off, mask=(rows[:, None] < N) & (cols[None, :] < K), other=0).to(
        tl.float32
    )
    weights = tl.reshape(anchor, (BN, BK // 64, 64)) * sc0[:, :, None]
    if DEPTH > 0:
        q = base // 2 + tl.arange(0, BK // 2)
        pair = rows[:, None] * (K // 2) + q[None, :]
        valid = (rows[:, None] < N) & (q[None, :] < K // 2)
        low = tl.load(D + (DEPTH - 1) * (N * K // 2) + pair, mask=valid, other=0).to(tl.int32)
        high = tl.load(D + N * K + pair, mask=valid, other=0).to(tl.int32) >> (4 * (DEPTH - 1))
        even = (low & 15) | ((high & 3) << 4)
        odd = (low >> 4) | ((high & 12) << 2)
        signed = (tl.join(even, odd) ^ 32) - 32
        sc = tl.load(S + DEPTH * (N * K // 64) + g, mask=ok, other=0.0).to(tl.float32)
        residual = tl.reshape(signed, (BN, BK // 64, 64)).to(tl.float32)
        weights = weights + sc[:, :, None] * residual
    return tl.reshape(weights, (BN, BK)).to(tl.bfloat16)


@triton.jit
def _dump(
    A,
    D,
    S,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    DEPTH: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    start = tl.program_id(1) * BK
    cols = start + tl.arange(0, BK)
    weights = _read_pairs(A, D, S, rows, start, N, K, DEPTH, BN, BK)
    tl.store(
        Y + rows[:, None] * K + cols[None, :],
        weights,
        mask=(rows[:, None] < N) & (cols[None, :] < K),
    )


@triton.jit
def _vector(
    X,
    A,
    D,
    S,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    DEPTH: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.full((BN,), 0.0, tl.float32)
    for j in range(0, tl.cdiv(K, BK)):
        start = j * BK
        cols = start + tl.arange(0, BK)
        x = tl.load(X + cols, mask=cols < K, other=0.0).to(tl.float32)
        weights = _read_pairs(A, D, S, rows, start, N, K, DEPTH, BN, BK)
        acc += tl.sum(weights.to(tl.float32) * x[None, :], axis=1)
    tl.store(Y + rows, acc, mask=rows < N)


@triton.jit
def _matrix(
    X,
    A,
    D,
    S,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    DEPTH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PARTS: tl.constexpr,
):
    shard = tl.program_id(1)
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    batch = tl.arange(0, BM)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for j in range(0, tl.cdiv(K, BK * PARTS)):
        start = (j * PARTS + shard) * BK
        cols = start + tl.arange(0, BK)
        x = tl.load(
            X + batch[:, None] * K + cols[None, :],
            mask=(batch[:, None] < M) & (cols[None, :] < K),
            other=0.0,
        )
        weights = _read_pairs(A, D, S, rows, start, N, K, DEPTH, BN, BK)
        acc = tl.dot(x, tl.trans(weights), acc)
    index = shard * M * N + batch[:, None] * N + rows[None, :]
    tl.store(Y + index, acc, mask=(batch[:, None] < M) & (rows[None, :] < N))


def dump(anchor, delta, steps, depth):
    """Diagnostic only. Never used on the measured generation path."""
    _validate(anchor, delta, steps, depth)
    n, k = anchor.shape
    out = torch.empty_like(anchor, dtype=torch.bfloat16)
    _dump[(triton.cdiv(n, 16), triton.cdiv(k, 128))](
        anchor, delta, steps, out, n, k, depth, 16, 128, num_warps=4
    )
    return out


def decode(x, anchor, delta, steps, depth, name):
    _validate(anchor, delta, steps, depth)
    n, k = anchor.shape
    if (
        x.ndim != 3
        or x.shape[1:] != (1, k)
        or x.shape[0] not in (1, 8, 32)
        or x.device != anchor.device
        or x.dtype != torch.bfloat16
        or not torch.is_inference_mode_enabled()
        or name not in layouts(len(x))
        or not permitted(len(x), n, k, 64, name)
    ):
        raise ValueError("Invalid input or layout for shared 8/6/6")
    m = len(x)
    spec = layouts(m)[name]
    x = x.contiguous()
    if depth == 0:
        return launch_compiled(x, anchor, steps[0], spec)
    bn, bk, parts, warps = spec
    y = x.new_empty((m, 1, n))
    if m == 1:
        _vector[(triton.cdiv(n, bn),)](
            x, anchor, delta, steps, y, n, k, depth, bn, bk, num_warps=warps, num_stages=2
        )
    else:
        partial = y if parts == 1 else y.new_empty((parts, m, n), dtype=torch.float32)
        _matrix[(triton.cdiv(n, bn), parts)](
            x,
            anchor,
            delta,
            steps,
            partial,
            m,
            n,
            k,
            depth,
            max(m, 16),
            bn,
            bk,
            parts,
            num_warps=warps,
            num_stages=3,
        )
        if parts > 1:
            _combine[(triton.cdiv(m * n, 256),)](partial, y, m * n, parts, 256, num_warps=4)
    return y
