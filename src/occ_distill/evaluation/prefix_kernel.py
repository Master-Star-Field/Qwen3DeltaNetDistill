"""Masked one-token GQA. Read complete cached keys directly from INT8, keep a BF16 tail."""

import math

import triton
import triton.language as tl

import torch

from occ_distill.evaluation.prefix_attention import check_decode


@triton.jit
def _pieces(
    Q,
    K,
    V,
    KS,
    VS,
    KT,
    VT,
    VALID,
    NUM,
    HI,
    DEN,
    SCALE: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
    T: tl.constexpr,
    P: tl.constexpr,
    PART: tl.constexpr,
):
    # A program owns one batch item, one KV head and one disjoint sequence range.
    section = tl.program_id(0)
    bh = tl.program_id(1)
    batch = bh // H
    replica = tl.arange(0, 16)
    d = tl.arange(0, D)
    q = tl.load(Q + (bh * R + replica[:, None]) * D + d[None, :], replica[:, None] < R, other=0.0)
    peak = tl.full([16], -1.0e30, tl.float32)
    count = tl.zeros([16], tl.float32)
    acc = tl.zeros([16, D], tl.float32)

    for offset in tl.range(0, PART, 64, num_stages=1):
        start = section * PART + offset
        idx = start + tl.arange(0, 64)
        keep = tl.load(VALID + batch * T + idx, idx < T, other=0).to(tl.int1)
        if start < N:
            # N is aligned to 64. One scale per channel over the entire key tile.
            rows = (bh * N + idx[:, None]) * D + d[None, :]
            ks = tl.load(KS + (bh * (N // 64) + start // 64) * D + d)
            ik = tl.load(K + rows).to(tl.float32)
            key = (ik * ks[None, :].to(tl.float32)).to(tl.bfloat16)
            iv = tl.load(V + rows).to(tl.float32)
            scales = tl.load(
                VS + (bh * N + idx[:, None]) * (D // 64) + tl.arange(0, D // 64)[None, :]
            )
            value = tl.reshape(
                tl.reshape(iv, (64, D // 64, 64)) * scales[:, :, None].to(tl.float32), (64, D)
            ).to(tl.bfloat16)
        else:
            live = (bh * (T - N) + idx[:, None] - N) * D + d[None, :]
            key = tl.load(KT + live, idx[:, None] < T, other=0.0)
            value = tl.load(VT + live, idx[:, None] < T, other=0.0)

        logits = tl.dot(q, tl.trans(key), out_dtype=tl.float32) * SCALE
        logits = tl.where(keep[None, :], logits, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(logits, axis=1))
        old = tl.exp(peak - new_peak)
        weights = tl.exp(logits - new_peak[:, None])
        count = count * old + tl.sum(weights, axis=1)
        acc = acc * old[:, None] + tl.dot(weights.to(tl.bfloat16), value, out_dtype=tl.float32)
        peak = new_peak
    pos = (bh * R + replica) * P + section
    tl.store(NUM + pos[:, None] * D + d[None, :], acc, replica[:, None] < R)
    tl.store(HI + pos, peak, replica < R)
    tl.store(DEN + pos, count, replica < R)


@triton.jit
def _merge(NUM, HI, DEN, Y, P: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    feature = tl.program_id(1) * 32 + tl.arange(0, 32)
    j = tl.arange(0, BLOCK)
    pos = row * P + j
    maxima = tl.load(HI + pos, j < P, other=-1.0e30)
    denominator = tl.load(DEN + pos, j < P, other=0.0)
    weights = tl.exp(maxima - tl.max(maxima, axis=0))
    total = tl.sum(denominator * weights, axis=0)
    values = tl.load(NUM + pos[:, None] * D + feature[None, :], j[:, None] < P, other=0.0)
    sums = tl.sum(values * weights[:, None], axis=0)
    tl.store(Y + row * D + feature, sums / tl.maximum(total, 1.0e-30))


def decode(query, prefix, mask, scale=None, *, part=512):
    check_decode(query, prefix, mask, scale)
    b, h, n, d = prefix.packed.keys.shape
    r = query.shape[1] // h
    t = prefix.capacity
    if (
        not query.is_cuda
        or d not in (64, 128, 256)
        or not 1 <= r <= 16
        or n == 0
        or n % 64
        or t <= n
        or part not in (128, 256, 512, 1024)
        or b * h * t * d >= 2**31
        or any(not a.is_contiguous() for a in (*vars(prefix.packed).values(), *prefix.tail))
    ):
        raise ValueError("Unsupported packed attention geometry")
    sections = triton.cdiv(t, part)
    tiles = (b * h * r, sections)
    num = torch.empty((*tiles, d), device=query.device, dtype=torch.float32)
    high = torch.empty(tiles, device=query.device, dtype=torch.float32)
    den = torch.empty_like(high)
    y = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    p = prefix.packed
    with torch.cuda.device(query.device):
        _pieces[(sections, b * h)](
            query.contiguous(),
            p.keys,
            p.values,
            p.key_step,
            p.value_step,
            *prefix.tail,
            mask.contiguous(),
            num,
            high,
            den,
            1.0 / math.sqrt(d) if scale is None else float(scale),
            h,
            r,
            d,
            n,
            t,
            sections,
            part,
            num_warps=4,
            num_stages=1,
        )
        _merge[(b * h * r, d // 32)](
            num, high, den, y, sections, d, triton.next_power_of_2(sections), num_warps=2
        )
    return y
