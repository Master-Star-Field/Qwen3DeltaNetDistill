"""BF16 serving checkpoint and actual W8/W6 archive. One copy of the tied vocabulary."""

import os
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from occ_distill.models import full_w6, tied_vocab

from .model import budget
from .protocol import LIMIT, sha


def bits(key):
    if key == "embedding.weight" or re.fullmatch(r"cells\.\d+\.projections\.\w+\.weight", key):
        return 8
    m = re.fullmatch(r"attention\.\d+\.(.*)\.weight", key)
    if m and m.group(1) in full_w6.SHAPES:
        return 6
    return 16


def layout(model):
    sizes = {6: 0, 8: 0, 16: 0}
    count = {6: 0, 8: 0, 16: 0}
    for k, w in model.state_dict().items():
        b = bits(k)
        if b != 16 and (w.ndim != 2 or w.shape[1] % 64):
            raise ValueError(f"group alignment {k}")
        sizes[b] += 2 * w.numel() if b == 16 else w.numel() * (8 * b + 2) // 64
        count[b] += 1
    if (
        count[6] != 56
        or count[8] != 49
        or sum(sizes.values()) + budget()["router"] != budget()["packed"]
        or sum(w.numel() * 2 for w in model.state_dict().values()) + budget()["router"]
        != budget()["bf16"]
    ):
        raise ValueError(f"text layout changed {sizes} {count}")
    return sizes


@torch.no_grad()
def encode(w, b):
    if (
        w.dtype != torch.bfloat16
        or not w.is_floating_point()
        or w.requires_grad
        or not torch.isfinite(w).all()
    ):
        raise ValueError("expected finite detached BF16")
    if b == 16:
        return w, None
    if b == 6:
        return full_w6.encode(w)
    if b != 8 or w.ndim != 2 or w.size(1) % 64:
        raise ValueError("unsupported type or shape")
    codes = torch.empty_like(w, dtype=torch.int8)
    scale = w.new_empty(w.shape[0], w.shape[1] // 64)
    for left in range(0, len(w), 1024):
        ix = slice(left, left + 1024)
        q, s = tied_vocab.fit(w[ix])
        codes[ix].copy_(q)
        scale[ix].copy_(s)
    return codes, scale


def decode(q, scale, b):
    if b == 16:
        if q.dtype != torch.bfloat16 or scale is not None:
            raise ValueError("unexpected direct tensor")
        return q
    if scale is None or scale.dtype != torch.bfloat16:
        raise ValueError("missing BF16 scale")
    if b == 6:
        full_w6.dimensions(q, scale)
        return tied_vocab.unpack(full_w6.unpack(q), scale)
    if (
        b == 8
        and q.dtype == torch.int8
        and q.ndim == 2
        and q.shape == (scale.shape[0], scale.shape[1] * 64)
    ):
        # Keep the temporary FP32 lookup table tile-sized.
        w = torch.empty_like(q, dtype=torch.bfloat16)
        for left in range(0, len(q), 1024):
            ix = slice(left, left + 1024)
            w[ix] = tied_vocab.unpack(q[ix], scale[ix])
        return w
    raise ValueError("unexpected packed tensor")


def descriptor(path):
    path = Path(path)
    with safe_open(path, framework="pt", device="cpu") as f:
        n = sum(f.get_tensor(k).nbytes for k in f.keys())
    return dict(file=path.name, bytes=path.stat().st_size, tensor_bytes=n, sha256=sha(path))


def save_tensors(tensors, path, expected):
    path = Path(path)
    n = sum(x.nbytes for x in tensors.values())
    if n != expected or n <= 0:
        raise ValueError(f"wrong tensor payload: {n} bytes instead of {expected}")
    tmp = path.with_suffix(".tmp")
    save_file(tensors, tmp)
    os.replace(tmp, path)
    record = descriptor(path)
    if record["tensor_bytes"] != expected:
        raise ValueError("serialization mismatch")
    return record


@torch.no_grad()
def export(student, path, *, packed):
    layout(student)
    payload = {}
    for name, w in student.state_dict().items():
        q, s = encode(w.detach().bfloat16().contiguous(), bits(name) if packed else 16)
        payload[name] = q.cpu()
        if s is not None:
            payload[name + ".scale"] = s.cpu()
    return save_tensors(
        payload, path, budget()["packed" if packed else "bf16"] - budget()["router"]
    )


@torch.no_grad()
def restore(student, path, desc, *, packed):
    """Materialize once for portable quality checks. This is not packed-kernel timing."""
    if descriptor(path) != desc:
        raise ValueError("wrong serving snapshot")
    ref = student.state_dict()
    expected = set(ref)
    if packed:
        expected.update(k + ".scale" for k in ref if bits(k) != 16)
    with safe_open(path, framework="pt", device="cpu") as f:
        if set(f.keys()) != expected:
            raise ValueError("wrong tensor set")
        for key, w in ref.items():
            b = bits(key) if packed else 16
            q = f.get_tensor(key).to(w.device)
            scale = None if b == 16 else f.get_tensor(key + ".scale").to(w.device)
            data = decode(q, scale, b)
            if data.shape != w.shape or not torch.isfinite(data).all():
                raise ValueError(f"corrupt tensor {key}")
            w.copy_(data)
            del q, scale, data
    student.eval().requires_grad_(False)
    return student


def validate_size(archive, router):
    n = archive["tensor_bytes"] + router["tensor_bytes"]
    total = archive["bytes"] + router["bytes"]
    if n != budget()["packed"] or n > LIMIT or total > LIMIT:
        raise ValueError("archive budget exceeded")
    return {"tensor_bytes": n, "files_bytes": total, "headroom": LIMIT - n, "max_bytes": LIMIT}
