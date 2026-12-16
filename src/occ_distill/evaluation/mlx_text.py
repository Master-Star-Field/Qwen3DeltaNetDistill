"""Use official affine MLX text tensors for matched CUDA quality evaluation.

All original weights are overwritten, including tied vocabulary. No quantizer
is fitted. Runtime memory/speed refer to the decoded CUDA model, never to MLX.
"""

import json
import math
from pathlib import Path

import torch

from occ_distill.runtime.io import sha256

REVISIONS = {
    "bf16": "f0434baedc7473d3d1020c4f0f4042f78e938c4e",
    "8bit": "20575061c8f5615fead8c5f234176eb9891cdd73",
    "6bit": "d7dd71fbb66d671c8900ef1c583c1b68fa59cbb4",
    "4bit": "5d0b8f24479d26b61d790235a1a2730991dac61f",
}
LANGUAGE = "language_model.model."
SUFFIXES = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".self_attn.q_norm.weight",
    ".self_attn.k_norm.weight",
)


def shifted(key):
    return key == "norm.weight" or key.endswith(SUFFIXES)


def recover(value, key):
    if value.dtype != torch.bfloat16:
        raise ValueError(f"Not a bf16 text tensor: {key}")
    if shifted(key):
        # Linear attention's gated RMSNorm uses a direct multiplicative scale.
        # Keep the centered scale in FP32 so that 1+weight recovers the export.
        return value.float() - 1
    if key.endswith(".conv1d.weight"):
        if value.shape != (8192, 4, 1):
            raise ValueError("Not a channels-last MLX kernel")
        return value.transpose(1, 2).contiguous()
    return value


def unpack(packed, bits):
    """Group-local little endian bit stream. 6-bit values can straddle uint32 words."""
    if (
        packed.dtype != torch.uint32
        or bits not in (4, 6, 8)
        or packed.ndim != 2
        or packed.shape[1] % (bits * 2)
    ):
        raise ValueError("Expected affine uint32 packing by 64 columns")
    x = packed.contiguous().view(torch.uint8)
    if bits == 8:
        return x
    if bits == 4:
        return torch.stack([x & 15, x >> 4], dim=-1).flatten(1)
    a, b, c = x.reshape(len(x), -1, 3).unbind(-1)
    return torch.stack(
        [a & 63, (a >> 6) | ((b & 15) << 2), (b >> 4) | ((c & 3) << 4), c >> 2], dim=-1
    ).flatten(1)


def dequantize(packed, scales, biases, bits):
    if (
        scales.shape != biases.shape
        or scales.dtype != torch.bfloat16
        or biases.dtype != scales.dtype
        or scales.ndim != 2
        or packed.shape != (len(scales), scales.shape[-1] * 2 * bits)
    ):
        raise ValueError("Affine metadata does not match packed weights")
    q = unpack(packed, bits).reshape(*scales.shape, 64)
    return (
        torch.addcmul(biases.float().unsqueeze(-1), q.float(), scales.float().unsqueeze(-1))
        .flatten(1)
        .to(torch.bfloat16)
    )


def check(source, tag, meta, *, verify=True):
    if (
        tag not in REVISIONS
        or meta["sha"] != REVISIONS[tag]
        or meta["repo"] != "occ-ai/OCC-4B-MLX-" + tag
    ):
        raise ValueError("Unpinned MLX variant")
    if source.resolve() != source or source.name != tag:
        raise ValueError("Unexpected MLX path")
    bits = 16 if tag == "bf16" else int(tag[0])
    paths = []
    for name, file in meta["files"].items():
        if name != "config.json" and not name.endswith(".safetensors"):
            continue
        p = source / name
        if (
            p.parent != source
            or p.resolve() != p
            or p.stat().st_size != file["bytes"]
            or ((verify or name == "config.json") and sha256(p) != file["sha256"])
        ):
            raise ValueError("Unverified MLX file")
        if name.endswith(".safetensors"):
            paths.append(p)
    cfg = json.loads((source / "config.json").read_text())
    if len(paths) != (2 if bits == 16 else 1) or cfg.get("quantization") != (
        None if bits == 16 else dict(mode="affine", bits=bits, group_size=64)
    ):
        raise ValueError("Unexpected MLX quantization scheme")
    return bits, sorted(paths)


@torch.inference_mode()
def apply(model, source, tag, meta, *, verify=True):
    """Verify all source keys against the unmodified OCC scaffold before scoring."""
    from safetensors import safe_open

    bits, files = check(Path(source), tag, meta, verify=verify)
    original = dict(model.named_parameters())
    if len(original) != 426 or model.training:
        raise ValueError("Wrong text backbone")
    counts = dict(affine=0, norm=0, conv=0, plain=0)
    consumed = set()
    seen = set()
    packed_bytes = 0
    mse = 0.0
    energy = 0.0
    worst = []
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as reader:
            keys = {k.removeprefix(LANGUAGE) for k in reader.keys() if k.startswith(LANGUAGE)}
            if seen & keys:
                raise ValueError("Duplicated model keys")
            seen.update(keys)
            for name in sorted(keys):
                if name not in original:
                    continue
                dst = original[name]
                tensor = reader.get_tensor(LANGUAGE + name)
                used = [tensor]
                consumed.add(name)
                if tensor.dtype == torch.uint32:
                    if bits == 16 or not name.endswith(".weight"):
                        raise ValueError("Unexpected bit packing")
                    base = name.removesuffix(".weight")
                    names = [base + ".scales", base + ".biases"]
                    s, b = (reader.get_tensor(LANGUAGE + k) for k in names)
                    used.extend([s, b])
                    consumed.update(names)
                    if dst.ndim != 2 or dst.shape != (len(s), s.shape[1] * 64):
                        raise ValueError("Packed shape mismatch")
                    for start in range(0, len(s), 1024):
                        part = slice(start, start + 1024)
                        new = dequantize(
                            tensor[part].to(dst.device),
                            s[part].to(dst.device),
                            b[part].to(dst.device),
                            bits,
                        )
                        if start == 0:
                            a = dst[:16].float()
                            err = (new[:16].float() - a).square().sum().item()
                            ref = a.square().sum().item()
                            mse += err
                            energy += ref
                            worst.append((math.sqrt(err / max(ref, 1e-15)), name))
                        dst[part].copy_(new)
                    counts["affine"] += 1
                else:
                    value = recover(tensor.to(dst.device), name)
                    if value.shape != dst.shape:
                        raise ValueError("MLX tensor layout mismatch")
                    if shifted(name):
                        counts["norm"] += 1
                        dst.data = value
                    else:
                        counts["conv" if name.endswith(".conv1d.weight") else "plain"] += 1
                        dst.copy_(value)
                packed_bytes += sum(v.numel() * v.element_size() for v in used)
    if (
        consumed != seen
        or not set(original) <= consumed
        or counts["norm"] != 81
        or counts["conv"] != 24
        or counts["affine"] != (0 if bits == 16 else 249)
    ):
        raise ValueError("MLX mapping is incomplete")
    relative = math.sqrt(mse / max(energy, 1e-15))
    if not math.isfinite(relative) or relative > 0.25:
        raise ValueError("Packed weights do not resemble the base checkpoint")
    return dict(
        repo=meta["repo"],
        revision=meta["sha"],
        bits=bits,
        counts=counts,
        keys=len(seen),
        file_bytes=sum(p.stat().st_size for p in files),
        language_storage_bytes=packed_bytes,
        preview_relative_error=relative,
        worst=sorted(worst, reverse=True)[:5],
        backend="CUDA BF16 decoded",
    )
