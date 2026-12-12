"""W6A16 inference on the full-attention layers. Read each triple of bytes once."""

import triton
import triton.language as tl

import torch

from occ_distill.models.full_w6 import dimensions
from occ_distill.models.loop_partition import layouts, permitted
from occ_distill.models.loop_partition_kernel import _combine


@triton.jit
def _read_four(
    Bank, S, rows, base, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    j = base // 4 + tl.arange(0, BK // 4)
    offset = rows[:, None] * (K // 4) + j[None, :]
    valid = (rows[:, None] < N) & (j[None, :] < K // 4)
    a = tl.load(Bank + offset, mask=valid, other=0).to(tl.int32)
    b = tl.load(Bank + N * (K // 4) + offset, mask=valid, other=0).to(tl.int32)
    c = tl.load(Bank + 2 * N * (K // 4) + offset, mask=valid, other=0).to(tl.int32)
    d = (a >> 6) | ((b >> 4) & 12) | ((c >> 2) & 48)
    # join appends a dimension. The two joins produce row-major a,b,c,d.
    unsigned = tl.join(tl.join(a & 63, c & 63), tl.join(b & 63, d))
    signed = (unsigned ^ 32) - 32
    t = base // 64 + tl.arange(0, BK // 64)
    g = rows[:, None] * (K // 64) + t[None, :]
    ok = (rows[:, None] < N) & (t[None, :] < K // 64)
    scale = tl.load(S + g, mask=ok, other=0.0).to(tl.float32)
    groups = tl.reshape(signed, (BN, BK // 64, 64)).to(tl.float32)
    return tl.reshape(groups * scale[:, :, None], (BN, BK)).to(tl.bfloat16)


@triton.jit
def _dump(
    Bank,
    S,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    start = tl.program_id(1) * BK
    cols = start + tl.arange(0, BK)
    weights = _read_four(Bank, S, rows, start, N, K, BN, BK)
    tl.store(
        Y + rows[:, None] * K + cols[None, :],
        weights,
        mask=(rows[:, None] < N) & (cols[None, :] < K),
    )


@triton.jit
def _vector(
    X,
    Bank,
    S,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.full((BN,), 0.0, tl.float32)
    for j in range(0, tl.cdiv(K, BK)):
        start = j * BK
        cols = start + tl.arange(0, BK)
        x = tl.load(X + cols, mask=cols < K, other=0.0).to(tl.float32)
        weights = _read_four(Bank, S, rows, start, N, K, BN, BK)
        acc += tl.sum(weights.to(tl.float32) * x[None, :], axis=1)
    tl.store(Y + rows, acc, mask=rows < N)


@triton.jit
def _matrix(
    X,
    Bank,
    S,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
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
        weights = _read_four(Bank, S, rows, start, N, K, BN, BK)
        acc = tl.dot(x, tl.trans(weights), acc)
    index = shard * M * N + batch[:, None] * N + rows[None, :]
    tl.store(Y + index, acc, mask=(batch[:, None] < M) & (rows[None, :] < N))


def expand(bank, step):
    n, k = dimensions(bank, step)
    if not bank.is_cuda:
        raise ValueError("CUDA required")
    out = step.new_empty((n, k))
    _dump[(triton.cdiv(n, 16), triton.cdiv(k, 128))](bank, step, out, n, k, 16, 128, num_warps=4)
    return out


def decode(x, bank, step, name):
    n, k = dimensions(bank, step)
    if (
        not bank.is_cuda
        or x.ndim != 3
        or x.shape[1:] != (1, k)
        or x.shape[0] not in (1, 8, 32)
        or x.device != bank.device
        or x.dtype != torch.bfloat16
        or not torch.is_inference_mode_enabled()
        or name not in layouts(len(x))
        or not permitted(len(x), n, k, 64, name)
    ):
        raise ValueError("Invalid input or layout for W6")
    m = len(x)
    spec = layouts(m)[name]
    x = x.contiguous()
    bn, bk, parts, warps = spec
    y = x.new_empty((m, 1, n))
    if m == 1:
        _vector[(triton.cdiv(n, bn),)](
            x, bank, step, y, n, k, bn, bk, num_warps=warps, num_stages=2
        )
    else:
        partial = y if parts == 1 else y.new_empty((parts, m, n), dtype=torch.float32)
        _matrix[(triton.cdiv(n, bn), parts)](
            x,
            bank,
            step,
            partial,
            m,
            n,
            k,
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
