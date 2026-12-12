"""Small-batch projection kernels. All offsets are rounded exactly once before the dot."""

import triton
import triton.language as tl


@triton.jit
def _matvec(
    X,
    W,
    C,
    S,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    acc = tl.full((R,), 0.0, tl.float32)
    for i in range(0, tl.cdiv(K, BK)):
        columns = i * BK + tl.arange(0, BK)
        loc = rows[:, None] * K + columns[None, :]
        mask = (rows[:, None] < N) & (columns[None, :] < K)
        base = tl.load(W + loc, mask=mask, other=0.0).to(tl.float32)
        code = tl.load(C + loc, mask=mask, other=0).to(tl.float32)
        scale = tl.load(S + loc // G, mask=mask, other=0.0).to(tl.float32)
        weight = (base + code * scale).to(tl.bfloat16).to(tl.float32)
        data = tl.load(X + columns, mask=columns < K, other=0.0).to(tl.float32)
        acc += tl.sum(weight * data[None, :], axis=1)
    tl.store(Y + rows, acc, mask=rows < N)


@triton.jit
def _small_gemm(
    X,
    W,
    C,
    S,
    Y,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    batch = tl.arange(0, BM)
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for i in range(0, tl.cdiv(K, BK)):
        columns = i * BK + tl.arange(0, BK)
        loc = rows[:, None] * K + columns[None, :]
        mask = (rows[:, None] < N) & (columns[None, :] < K)
        base = tl.load(W + loc, mask=mask, other=0.0).to(tl.float32)
        code = tl.load(C + loc, mask=mask, other=0).to(tl.float32)
        scale = tl.load(S + loc // G, mask=mask, other=0.0).to(tl.float32)
        weight = (base + code * scale).to(tl.bfloat16)
        data = tl.load(
            X + batch[:, None] * K + columns[None, :],
            mask=(batch[:, None] < M) & (columns[None, :] < K),
            other=0.0,
        )
        acc = tl.dot(data, tl.trans(weight), acc)
    index = batch[:, None] * N + rows[None, :]
    tl.store(Y + index, acc, mask=(batch[:, None] < M) & (rows[None, :] < N))


def fused(x, core, codes, scales, group, batch, rows, columns):
    output = x.new_empty((batch, 1, rows))
    if batch == 1:
        _matvec[(triton.cdiv(rows, 4),)](
            x,
            core,
            codes,
            scales,
            output,
            rows,
            columns,
            group,
            4,
            512,
            num_warps=4,
            num_stages=2,
        )
    else:
        _small_gemm[(triton.cdiv(rows, 32),)](
            x,
            core,
            codes,
            scales,
            output,
            batch,
            rows,
            columns,
            group,
            max(16, batch),
            32,
            64,
            num_warps=2,
            num_stages=3,
        )
    return output
