"""Optional decode-only Triton projections for the trained relaxed loop.

The caller chooses a kernel only after an output check on the deployment GPU.
Depth zero is ordinary BF16. Other depths unpack the matching offset into
registers. No layer-sized temporary is allocated in the fused path.
"""

import torch


def dispatch_shape(x, core, codes, scales, group):
    if (
        x.ndim != 3
        or x.shape[1] != 1
        or x.shape[0] not in (1, 8, 32)
        or core.ndim != 2
        or x.shape[-1] != core.shape[1]
        or codes.shape != core.shape
        or group not in (16, 32, 64, 128)
        or core.shape[1] % group
        or scales.shape != (core.shape[0], core.shape[1] // group)
    ):
        raise ValueError("Invalid decode geometry")
    if codes.dtype != torch.int8 or any(t.dtype != torch.bfloat16 for t in (core, x, scales)):
        raise ValueError("Expected bf16 operands and packed int8 offsets")
    if not all(t.is_contiguous() and t.device == x.device for t in (core, codes, scales)):
        raise ValueError("Packed projection layout mismatch")
    return x.shape[0], core.shape[0], core.shape[1]


def tiled_reference(x, core, codes, scales, group, tile=512):
    """Slow portable implementation for tests of layout, centering and rounding."""
    b, n, k = dispatch_shape(x, core, codes, scales, group)
    if tile < group or tile % group:
        raise ValueError("Keep quantization groups together")
    y = torch.zeros((b, n), device=x.device)
    for i in range(0, k, tile):
        scale = scales[:, i // group : (i + tile) // group].float().repeat_interleave(group, dim=1)
        w = (core[:, i : i + tile].float() + codes[:, i : i + tile].float() * scale).bfloat16()
        y += x[:, 0, i : i + tile].float() @ w.float().T
    return y.bfloat16()[:, None]


def project(x, core, codes, scales, group):
    from occ_distill.models.loop_partition import active, specialized
    from occ_distill.models.loop_decode_kernel import fused

    b, n, k = dispatch_shape(x, core, codes, scales, group)
    if not (x.is_cuda and torch.is_inference_mode_enabled()):
        raise RuntimeError("The optional projection is inference-only")
    plan = active(b, n, k, group)
    if plan == "native":
        from occ_distill.models.loop_delta_kernel import expand

        return torch.nn.functional.linear(x, expand(core, codes, scales, group))
    if plan != "legacy":
        return specialized(x, core, codes, scales, group, plan)
    return fused(x.contiguous(), core, codes, scales, group, b, n, k)


def configure(model, batches=()):
    from occ_distill.models.loop_delta import LoopLinear

    chosen = tuple(sorted(set(batches)))
    if not set(chosen).issubset({1, 8, 32}):
        raise ValueError("Unauthorized decode batch size")
    found = 0
    for layer in model.modules():
        if isinstance(layer, LoopLinear):
            layer.decode_batches = chosen
            layer.decode_layout = None
            found += 1
    if not found:
        raise ValueError("The model has no loop projections")
    return found
