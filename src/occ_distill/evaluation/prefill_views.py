"""One masked GQA prefill call for one sequence, independent of cache precision.

KV groups become the batch dimension. Each group broadcasts its single head
to the corresponding set of query heads. A stride-zero view is passed directly
to SDPA. The backend may still allocate temporary storage, measured separately.
"""

import math

import torch
from torch.nn import functional as F


def operands(q, k, v, mask):
    if (
        q.ndim != 4
        or k.ndim != 4
        or v.shape != k.shape
        or q.size(0) != 1
        or k.size(0) != 1
        or q.size(3) != k.size(3)
        or not k.numel()
        or not q.numel()
        or q.size(1) % k.size(1)
        or not 1 < q.size(2) <= k.size(2)
        or not torch.is_floating_point(q)
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or mask is None
        or mask.dtype != torch.bool
        or mask.shape != (1, 1, q.size(2), k.size(2))
        or any(z.device != q.device for z in (k, v, mask))
    ):
        raise ValueError("Expected one masked query block and complete grouped cache")
    heads = k.size(1)
    replicas = q.size(1) // heads
    t, d = q.shape[2:]
    # Splitting one dimension is always a view, even on transposed Q/K/V.
    query = q[0].view(heads, replicas, t, d)
    key = k[0].unsqueeze(1).expand(-1, replicas, -1, -1)
    value = v[0].unsqueeze(1).expand(-1, replicas, -1, -1)
    return query, key, value, mask.expand(heads, -1, -1, -1)


def attention(q, k, v, mask, *, scale=None):
    if scale is not None and not math.isfinite(scale):
        raise ValueError("Non-finite scale")
    query, key, value, keep = operands(q, k, v, mask)
    result = F.scaled_dot_product_attention(
        query, key, value, attn_mask=keep, dropout_p=0.0, scale=scale
    )
    return result.reshape_as(q).contiguous()
