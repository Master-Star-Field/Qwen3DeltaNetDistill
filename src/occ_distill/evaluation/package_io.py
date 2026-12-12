"""A flat, hash-bound student package. Loading needs no original weights or calibration data."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.models.deployment import nbytes, tensors, blueprint, assign_exact
from occ_distill.evaluation.loader_probe import tensor_hash
from occ_distill.evaluation.frozen_student import CONFIG, PARENT, digest, validate_receipt
from occ_distill.evaluation.paired_reasoning import read

FORMAT = "occ-loop-inference-v1"
TOKENIZER = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
FILES = ("text-config.json", "tokenizer.json", "model.safetensors")
CACHE = ("native", "grouped", "prefix", "prefix_arena", "batched")


def check_tensor_layout(model, spec):
    found = tensors(model)
    if set(found) != set(spec) or not found:
        raise ValueError("Missing or unexpected parameters/buffers")
    for k, v in found.items():
        ref = spec[k]
        if v.is_meta or v.shape != ref.shape or v.dtype != ref.dtype:
            raise ValueError(f"Bad tensor layout: {k}")
    return found


def save_weights(path, model):
    """The real shapes are checked before copying. Independent rotary buffers are included."""
    if (
        path.exists()
        or path.is_symlink()
        or model.training
        or any(p.requires_grad for p in model.parameters())
    ):
        raise ValueError("A fresh path and frozen tensors are required")
    values = tensors(model)
    if not values or any(t.is_meta or t.layout != torch.strided for t in values.values()):
        raise ValueError("Invalid source tensors")
    cpu = {k: v.detach().to(device="cpu", copy=True).contiguous() for k, v in values.items()}
    for key, v in cpu.items():
        if v.is_floating_point():
            for chunk in v.reshape(-1).split(4 * 2**20):
                if not torch.isfinite(chunk).all():
                    raise ValueError(f"Nonfinite source: {key}")
    save_file(cpu, path, metadata={"format": FORMAT})
    return dict(total_bytes=nbytes(values), tensor_sha256=tensor_hash(cpu.items()), count=len(cpu))


def assign_weights(path, model, device):
    with safe_open(path, framework="pt", device=str(device)) as f:
        if f.metadata() != {"format": FORMAT}:
            raise ValueError("Unrecognized tensor format")
        return assign_exact(model, f)


def validate_meta(manifest):
    if (
        set(manifest)
        != {
            "version",
            "parent",
            "base",
            "frozen",
            "cache",
            "prefill",
            "selection",
            "vocab",
            "count",
            "total_bytes",
            "tensor_sha256",
            "files",
        }
        or manifest["version"] != FORMAT
        or manifest["parent"] != PARENT
        or manifest["base"] != CONFIG
        or manifest["cache"] not in CACHE
        or manifest["prefill"] != 256
        or set(manifest["files"]) != set(FILES)
        or manifest["files"]["tokenizer.json"] != TOKENIZER
        or set(manifest["vocab"]) != {"eos", "pad", "size"}
        or manifest["vocab"]["size"] != 248320
        or not all(
            type(manifest["vocab"][k]) is int and 0 <= manifest["vocab"][k] < 248320
            for k in ("eos", "pad")
        )
        or not all(
            digest(x)
            for x in [*manifest["files"].values(), manifest["tensor_sha256"], manifest["selection"]]
        )
    ):
        raise ValueError("Unknown format or inconsistent deployment metadata")
    validate_receipt(manifest["frozen"])
    if (
        manifest["total_bytes"] != manifest["frozen"]["receipt"]["after"]
        or not 1 <= manifest["count"] <= 1000
    ):
        raise ValueError("Unexpected deployment size")


def export(folder, model, source, cfg, tokenizer, *, cache, prefill, selection):
    """Export a deployable text model. source is the verified OCC snapshot directory."""
    folder, source = Path(folder), Path(source)
    if (
        folder.exists()
        or folder.resolve() != folder
        or cache not in CACHE
        or prefill != 256
        or not digest(selection)
        or sha256(source / "config.json") != CONFIG
        or sha256(source / "tokenizer.json") != TOKENIZER
    ):
        raise ValueError("Unverified export inputs")
    pin = cfg["frozen"]
    validate_receipt(pin)
    cfg_text = read(source / "config.json")["text_config"]
    text = {
        k: v
        for k, v in cfg_text.items()
        if not k.startswith("_") and not any(s in k for s in ("path", "directory", "label"))
    }
    if "/" in json.dumps(text):
        raise ValueError("Unexpected configuration path")
    skeleton = blueprint(text, pin["receipt"], fused=True)
    check_tensor_layout(model, tensors(skeleton))
    folder.mkdir(mode=0o700, parents=False, exist_ok=False)
    atomic_json(folder / FILES[0], text)
    (folder / FILES[1]).write_bytes((source / FILES[1]).read_bytes())
    summary = save_weights(folder / FILES[2], model)
    meta = dict(
        version=FORMAT,
        parent=PARENT,
        base=CONFIG,
        frozen=pin,
        cache=cache,
        prefill=prefill,
        selection=selection,
        vocab=dict(size=248320, eos=tokenizer.eos_token_id, pad=tokenizer.pad_token_id),
        files={k: sha256(folder / k) for k in FILES},
        **summary,
    )
    validate_meta(meta)
    atomic_json(folder / "manifest.json", meta)
    return sha256(folder / "manifest.json")


def verify_files(folder, expected):
    folder = Path(folder)
    path = folder / "manifest.json"
    if (
        not digest(expected)
        or not folder.is_dir()
        or path.resolve() != path
        or not path.is_file()
        or sha256(path) != expected
    ):
        raise ValueError("Invalid package manifest")
    meta = read(path)
    validate_meta(meta)
    for name in FILES:
        file = folder / name
        if file.resolve() != file or not file.is_file() or sha256(file) != meta["files"][name]:
            raise ValueError("Package checksum mismatch")
    return meta


def load(folder, expected, *, device="cuda", verify_tensors=True):
    folder = Path(folder)
    meta = verify_files(folder, expected)
    target = torch.device(device)
    model = blueprint(
        read(folder / FILES[0]), meta["frozen"]["receipt"], fused=target.type == "cuda"
    )
    if len(tensors(model)) != meta["count"]:
        raise ValueError("Changed architecture")
    assign_weights(folder / FILES[2], model, target)
    values = tensors(model)
    if nbytes(values) != meta["total_bytes"] or any(
        t.device.type != target.type for t in values.values()
    ):
        raise ValueError("Inconsistent loaded storage")
    if verify_tensors and tensor_hash(values.items()) != meta["tensor_sha256"]:
        raise ValueError("Tensor digest mismatch after reload")
    return model, meta


def runtime(model, meta):
    """Create the same evaluation driver as in the paired trials without opening a base model."""
    from occ_distill.evaluation import kv_layout, prefix_attention
    from occ_distill.evaluation.engine import Engine
    from occ_distill.evaluation.prefix_engine import PrefixEngine

    validate_meta(meta)
    mode = meta["cache"]
    if any(not t.is_cuda for t in tensors(model).values()) or model.training:
        raise ValueError("The FLA engine requires a CUDA evaluation model")
    cls = PrefixEngine if mode in ("prefix", "prefix_arena") else Engine
    obj = cls.__new__(cls)
    obj.model = model
    obj.state = obj.shape = obj.graph = obj.step_logits = obj.step_ids = None
    obj.prefill_tokens = meta["prefill"]
    obj.cache_quantum = 2048 if mode in ("native", "batched") else 128
    obj.prefill_layout = mode if mode in ("batched", "grouped") else "standard"
    if mode in ("batched", "grouped"):
        kv_layout.install(model, batched=mode == "batched")
    elif mode in ("prefix", "prefix_arena"):
        obj._request = None
        obj.fixed_workspace = mode == "prefix_arena"
        obj.backend = "fused"
        prefix_attention.install(model)
    return obj
