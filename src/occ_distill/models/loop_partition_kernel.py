"""Independent FP32 partial sums for small-batch, weight-only recurrent projections."""

import triton
import triton.language as tl

import torch


@triton.jit
def _weights(
    W,
    C,
    S,
    rows,
    base,
    N: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_BASE: tl.constexpr,
    VISIT: tl.constexpr,
):
    cols = base + tl.arange(0, BK)
    off = rows[:, None] * K + cols[None, :]
    valid = (rows[:, None] < N) & (cols[None, :] < K)
    group_cols = base // G + tl.arange(0, BK // G)
    sc = tl.load(
        S + rows[:, None] * (K // G) + group_cols[None, :],
        mask=(rows[:, None] < N) & (group_cols[None, :] < K // G),
        other=0.0,
    ).to(tl.float32)
    if VISIT >= 0:
        word = tl.load(C + off, mask=valid, other=0).to(tl.int32)
        hi = (word >> (1 + 5 * VISIT)) & 31
        code = ((hi - 16) * 2 + (word & 1)).to(tl.float32)
    else:
        code = tl.load(C + off, mask=valid, other=0).to(tl.float32)
    # One scale per quantization group. Broadcast only after loading it.
    delta = tl.reshape(tl.reshape(code, (BN, BK // G, G)) * sc[:, :, None], (BN, BK))
    if HAS_BASE:
        core = tl.load(W + off, mask=valid, other=0.0).to(tl.float32)
        delta = core + delta
    return delta.to(tl.bfloat16)


@triton.jit
def _vector(
    X,
    W,
    C,
    S,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_BASE: tl.constexpr,
    VISIT: tl.constexpr,
):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.full((BN,), 0.0, tl.float32)
    for j in range(0, tl.cdiv(K, BK)):
        start = j * BK
        cols = start + tl.arange(0, BK)
        vector = tl.load(X + cols, mask=cols < K, other=0.0).to(tl.float32)
        weight = _weights(W, C, S, rows, start, N, K, G, BN, BK, HAS_BASE, VISIT)
        acc += tl.sum(weight.to(tl.float32) * vector[None, :], axis=1)
    tl.store(Y + rows, acc, mask=rows < N)


@triton.jit
def _matrix(
    X,
    W,
    C,
    S,
    D,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    PARTS: tl.constexpr,
    HAS_BASE: tl.constexpr,
    VISIT: tl.constexpr,
):
    shard = tl.program_id(1)
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    batch = tl.arange(0, BM)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for j in range(0, tl.cdiv(K, PARTS * BK)):
        start = (j * PARTS + shard) * BK
        cols = start + tl.arange(0, BK)
        x = tl.load(
            X + batch[:, None] * K + cols[None, :],
            mask=(batch[:, None] < M) & (cols[None, :] < K),
            other=0.0,
        )
        weight = _weights(W, C, S, rows, start, N, K, G, BN, BK, HAS_BASE, VISIT)
        acc = tl.dot(x, tl.trans(weight), acc)
    index = shard * M * N + batch[:, None] * N + rows[None, :]
    tl.store(D + index, acc, mask=(batch[:, None] < M) & (rows[None, :] < N))


@triton.jit
def _combine(D, Y, total: tl.constexpr, PARTS: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    parts = tl.arange(0, PARTS)
    v = tl.load(D + parts[:, None] * total + cols[None, :], mask=cols[None, :] < total, other=0.0)
    tl.store(Y + cols, tl.sum(v, axis=0), mask=cols < total)


def launch(x, w, c, s, group, spec):
    return _launch(x, w, c, s, group, spec, True)


def launch_compiled(x, code, step, spec):
    return _launch(x, code, code, step, 64, spec, False)


def launch_lowbits(x, word, step, depth, spec):
    return _launch(x, word, word, step, 64, spec, False, depth)


def _launch(x, w, c, s, group, spec, has_base, visit=-1):
    n, k = w.shape
    m = x.shape[0]
    bn, bk, parts, warps = spec
    y = x.new_empty((m, 1, n))
    if m == 1:
        _vector[(triton.cdiv(n, bn),)](
            x, w, c, s, y, n, k, group, bn, bk, has_base, visit, num_warps=warps, num_stages=2
        )
    else:
        d = y if parts == 1 else x.new_empty((parts, m, n), dtype=torch.float32)
        _matrix[(triton.cdiv(n, bn), parts)](
            x,
            w,
            c,
            s,
            d,
            m,
            n,
            k,
            group,
            max(16, m),
            bn,
            bk,
            parts,
            has_base,
            visit,
            num_warps=warps,
            num_stages=3,
        )
        if parts > 1:
            _combine[(triton.cdiv(m * n, 256),)](d, y, m * n, parts, 256, num_warps=4)
    return y
