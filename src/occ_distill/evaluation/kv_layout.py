"""Optional, exact-size-grouped BF16 KV allocation and GQA prefill.

No cache quantization or position changes. A shared mask is applied to
each query-head group. The optional rectangular causal path is only valid
for a whole unpadded prefill and must never be used for a padded batch.
"""

import math
from copy import copy

import torch
import torch.nn.functional as F

KEY = "occ_kv_prefill_v1"
LAYOUTS = ("standard", "grouped", "aligned", "batched")
BATCHED_KEY = KEY + "_batched"
QUANTA = (128, 2048)


def capacity(width, max_new, quantum):
    if (
        type(quantum) is not int
        or quantum not in QUANTA
        or type(width) is not int
        or type(max_new) is not int
        or width <= 0
        or max_new < 0
    ):
        raise ValueError("Invalid attention cache request")
    return ((width + max_new + quantum - 1) // quantum) * quantum


def can_align(layout, lengths):
    return layout == "aligned" and len(set(lengths)) == 1 and min(lengths) > 1


def grouped(q, k, v, mask, *, scale=None):
    """Match contiguous GQA head assignment with no expanded K/V tensor."""
    if (
        q.ndim != 4
        or k.ndim != 4
        or v.shape != k.shape
        or q.shape[0] != k.shape[0]
        or q.shape[3] != k.shape[3]
        or k.shape[1] <= 0
        or q.shape[1] % k.shape[1]
        or q.shape[2] > k.shape[2]
        or min(q.shape) <= 0
        or q.device != k.device
        or k.device != v.device
        or q.dtype != k.dtype
        or q.dtype != v.dtype
        or (scale is not None and not math.isfinite(scale))
    ):
        raise ValueError("Incompatible attention tensors")
    b, h, t, d = q.shape
    _, heads, s, _ = k.shape
    replicas = h // heads
    if mask is None:
        if t == 1:
            raise ValueError("Implicit alignment requires an unpadded prefill")
        from torch.nn.attention.bias import causal_lower_right

        if q.is_cuda:
            params = torch.backends.cuda.SDPAParams(q, k, v, None, 0.0, False, True)
            if not torch.backends.cuda.can_use_flash_attention(params):
                raise ValueError("Aligned path requires a compatible FlashAttention kernel")
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=causal_lower_right(t, s), dropout_p=0.0, scale=scale, enable_gqa=True
        )
    if mask.shape != (b, 1, t, s) or mask.dtype != torch.bool or mask.device != q.device:
        raise ValueError("A boolean shared-head mask is required")
    if t == 1:
        # Same grouping used by the installed Transformers single-query decoder.
        y = F.scaled_dot_product_attention(
            q.reshape(b, heads, replicas, d), k, v, attn_mask=mask, dropout_p=0.0, scale=scale
        )
        return y.reshape(b, h, t, d)
    # A query at head (kv_head * replicas + j) always sees exactly kv_head.
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    for j in range(replicas):
        y = F.scaled_dot_product_attention(
            q[:, j::replicas], k, v, attn_mask=mask, dropout_p=0.0, scale=scale
        )
        out[:, j::replicas].copy_(y)
    return out


def _attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    if (
        module.training
        or dropout != 0
        or not torch.is_inference_mode_enabled()
        or kwargs.get("position_bias") is not None
        or query.shape[1] != module.num_key_value_groups * key.shape[1]
    ):
        raise ValueError("This masked GQA route is for plain frozen OCC inference only")
    output = grouped(query, key, value, attention_mask, scale=scaling)
    return output.transpose(1, 2).contiguous(), None


def batched_route(batch, tokens):
    if type(batch) is not int or type(tokens) is not int or min(batch, tokens) <= 0:
        raise ValueError("Invalid attention shape")
    return "grouped" if batch >= 8 and tokens > 1 else "standard"


def _batched(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    from transformers.models.qwen3_5.modeling_qwen3_5 import ALL_ATTENTION_FUNCTIONS

    if module.training or dropout != 0.0 or not torch.is_inference_mode_enabled():
        raise ValueError("Batch-aware attention is restricted to frozen inference")
    route = batched_route(query.shape[0], query.shape[2])
    if query.shape[2] > 1:
        module.occ_prefill_routes.add(route)
    function = _attention if route == "grouped" else ALL_ATTENTION_FUNCTIONS["sdpa"]
    return function(
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs
    )


def install(model, *, batched=False):
    """Set a private attention configuration on each full-attention layer only."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import ALL_ATTENTION_FUNCTIONS

    modules = [layer.self_attn for layer in model.layers if layer.block_type == "full_attention"]
    if not modules or any(m.training or m.config._attn_implementation != "sdpa" for m in modules):
        raise ValueError("Expected standard frozen SDPA attention")
    name, callback = (BATCHED_KEY, _batched) if batched else (KEY, _attention)
    if name in ALL_ATTENTION_FUNCTIONS and ALL_ATTENTION_FUNCTIONS[name] is not callback:
        raise ValueError("Unexpected attention override")
    ALL_ATTENTION_FUNCTIONS[name] = callback
    for m in modules:
        m.config = copy(m.config)
        if batched:
            m.occ_prefill_routes = set()
        m.config._attn_implementation = name
    return len(modules)
