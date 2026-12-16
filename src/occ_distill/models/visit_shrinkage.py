"""OAS-style shrinkage on normalized, uncentered visit Gram matrices.

Applies equation 23 from Chen et al. (arXiv:0907.4698) after column
normalization. A heuristic on correlated token streams, not a population
optimality statement. The raw per-channel energy is exactly preserved.
"""

import math

import torch


def estimate(p, n, norm2):
    if (
        type(p) is not int
        or p < 1
        or type(n) is not int
        or n < 1
        or not math.isfinite(norm2)
        or norm2 < p - 1e-4 * p
        or norm2 > p * p * 1.0001
    ):
        raise ValueError("Invalid trace, width or sample count")
    if p < 2 or norm2 <= p:
        return 1.0
    fraction = ((1.0 - 2.0 / p) * norm2 + p * p) / ((n + 1.0 - 2.0 / p) * (norm2 - p))
    return min(fraction, 1.0)


@torch.no_grad()
def shrink(raw, observations):
    if (
        raw.ndim != 2
        or len(raw) != raw.size(1)
        or not raw.numel()
        or raw.dtype != torch.float32
        or not torch.isfinite(raw).all()
        or (raw.diagonal() < 0).any()
    ):
        raise ValueError("Invalid second moment matrix")
    diag = raw.diagonal()
    used = diag > 0
    count = int(used.sum())
    if not count:
        raise ValueError("Empty signal")
    inv = torch.where(used, diag.rsqrt(), 0.0)
    # Accumulate in double without a K x K double or boolean workspace.
    value = raw.new_zeros((), dtype=torch.float64)
    for i in range(0, len(raw), 512):
        view = slice(i, i + 512)
        b = raw[view]
        corr = b * inv * inv[view, None]
        # Near-orthogonal, high-energy columns can differ by several raw units
        # when FP32 dot products are reduced in different orders. Compare in
        # correlation units so the symmetry check is invariant to rescaling.
        reverse = raw.T[view] * inv * inv[view, None]
        if not torch.allclose(corr, reverse, atol=2.0e-6, rtol=2.0e-5):
            raise ValueError("Unexpected asymmetric Gram")
        if ((corr.abs() > 1.0001) | ((~(used[view, None] & used)) & (b != 0))).any():
            raise ValueError("Invalid channel correlation or zero coordinates")
        value += corr.square().sum(dtype=torch.float64)
    norm2 = float(value)
    alpha = estimate(count, observations, norm2)
    result = raw * (1.0 - alpha)
    result.diagonal().copy_(diag)
    return result, dict(alpha=alpha, trace_square=norm2, channels=count, observations=observations)
