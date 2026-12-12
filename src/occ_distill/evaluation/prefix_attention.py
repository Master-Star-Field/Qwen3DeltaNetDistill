"""Frozen grouped-query attention over compressed immutable keys and a BF16 tail."""

import math
import weakref
from copy import copy

import torch

from occ_distill.evaluation.kv_layout import grouped

KEY = "occ_prefix_asymmetric_v1"


def check_decode(q, prefix, mask, scale):
    b, h, n, d = prefix.packed.keys.shape
    if (
        q.ndim != 4
        or q.shape[0] != b
        or q.shape[1] % h
        or q.shape[-2:] != (1, d)
        or q.dtype != torch.bfloat16
        or mask.dtype != torch.bool
        or mask.shape != (b, 1, 1, prefix.capacity)
        or q.device != mask.device
        or q.device != prefix.packed.keys.device
        or prefix.cursor != prefix.prompt
        or n != prefix.end
        or scale is not None
        and (not math.isfinite(scale) or scale <= 0)
    ):
        raise ValueError("Incompatible prefix attention tensors")


def expanded(q, prefix, mask, scale=None):
    """Slow reference for tests. The packed prefix is expanded in full."""
    check_decode(q, prefix, mask, scale)
    if prefix.end:
        before = prefix.packed.decode(0, prefix.end)
        pair = [torch.cat((a, b), dim=2) for a, b in zip(before, prefix.tail, strict=True)]
    else:
        pair = prefix.tail
    return grouped(q, *pair, mask, scale=scale)


def partitioned(q, prefix, mask, scale=None, *, part=256, partials_dtype=torch.float32):
    """Two-pass reference to verify the online denominator across disjoint cache parts."""
    check_decode(q, prefix, mask, scale)
    if type(part) is not int or part < 64 or part % 64:
        raise ValueError("Invalid attention part size")
    b, h, _, d = prefix.packed.keys.shape
    query = q.float().reshape(b, h, -1, d)
    alpha = (1 / math.sqrt(d)) if scale is None else scale
    maxima = []
    sums = []
    outputs = []
    for start in range(0, prefix.capacity, part):
        end = min(start + part, prefix.capacity)
        # Each partition may straddle the compressed/live boundary.
        halves = []
        if start < prefix.end:
            halves.append(prefix.packed.decode(start, min(prefix.end, end)))
        if end > prefix.end:
            halves.append(
                [v[:, :, max(start - prefix.end, 0) : end - prefix.end] for v in prefix.tail]
            )
        k, v = (torch.cat(z, dim=2) for z in zip(*halves, strict=True))
        score = (query @ k.float().transpose(2, 3)) * alpha
        valid = mask[:, :, :, start:end]
        logits = score.masked_fill(~valid, -torch.inf)
        m = logits.amax(-1, keepdim=True)
        weights = torch.exp(logits - torch.where(torch.isfinite(m), m, 0.0))
        maxima.append(m)
        sums.append(weights.sum(-1, keepdim=True))
        outputs.append(weights.to(partials_dtype).float() @ v.float())
    maxima = torch.stack(maxima)
    normalizer = maxima.amax(0)
    ratio = torch.exp(maxima - torch.where(torch.isfinite(normalizer), normalizer, 0.0))
    denom = (ratio * torch.stack(sums)).sum(0)
    numer = (ratio * torch.stack(outputs)).sum(0)
    return (numer / denom.clamp_min(1.0e-30)).view_as(q).to(q.dtype)


def attach(layer, prefix, backend):
    if backend not in ("reference", "fused"):
        raise ValueError("Unsupported prefix decoder")
    layer._occ_prefix = weakref.ref(prefix)
    layer._occ_prefix_backend = backend


def _attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    if (
        module.training
        or dropout != 0
        or not torch.is_inference_mode_enabled()
        or kwargs.get("position_bias") is not None
        or query.shape[1] != module.num_key_value_groups * key.shape[1]
    ):
        raise ValueError("Unsupported attention mode")
    ref = getattr(module, "_occ_prefix", None)
    prefix = ref() if ref is not None else None
    if prefix is not None and key is prefix.tail[0] and value is prefix.tail[1]:
        if module._occ_prefix_backend == "fused" and prefix.end:
            from occ_distill.evaluation.prefix_kernel import decode

            out = decode(query, prefix, attention_mask, scaling)
        else:
            out = expanded(query, prefix, attention_mask, scale=scaling)
    else:
        if key.shape[2] != attention_mask.shape[-1]:
            raise RuntimeError("The live tail must remain bound to its packed prefix")
        if (
            getattr(module, "occ_single_views", False)
            and query.shape[0] == 1
            and query.shape[2] > 1
        ):
            from occ_distill.evaluation.prefill_views import attention

            out = attention(query, key, value, attention_mask, scale=scaling)
            module.occ_view_calls += 1
        else:
            out = grouped(query, key, value, attention_mask, scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def install(model):
    from transformers.models.qwen3_5.modeling_qwen3_5 import ALL_ATTENTION_FUNCTIONS

    modules = [layer.self_attn for layer in model.layers if layer.block_type == "full_attention"]
    if not modules or any(m.training or m.config._attn_implementation != "sdpa" for m in modules):
        raise ValueError("Expected standard frozen SDPA attention")
    if KEY in ALL_ATTENTION_FUNCTIONS and ALL_ATTENTION_FUNCTIONS[KEY] is not _attention:
        raise ValueError("Unexpected prefix attention override")
    ALL_ATTENTION_FUNCTIONS[KEY] = _attention
    for m in modules:
        m.config = copy(m.config)
        m.config._attn_implementation = KEY
