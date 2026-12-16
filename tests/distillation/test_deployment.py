from copy import deepcopy

import pytest
from occ_distill.models import deployment as d
from occ_distill.evaluation import package_io as io
from occ_distill.models.loop_delta import LoopLinear
from occ_distill.models.tied_vocab import FrozenVocabulary
from occ_distill.models.loop_lowbits import ResidueProjection
from occ_distill.models.loop_compiled import CompiledProjection
from occ_distill.evaluation.frozen_student import BEFORE, ORIGINS
from occ_distill.models.shared_corrections import SharedProjection

import torch
from torch import nn
from safetensors.torch import save_file


def miniature(method):
    rng = torch.Generator().manual_seed(852)
    before = nn.Module()
    after = nn.Module()
    values = torch.randn(3, 32, 128, generator=rng).bfloat16()
    origin = LoopLinear(nn.Linear(128, 32, bias=False, dtype=torch.bfloat16), 64, trainable=False)
    origin.initialize(values.unbind(0), 1)
    origin.eval()
    moments = torch.rand(3, 128, generator=rng)
    scheme = {(b, 32, 128, 64): "native" for b in (1, 8, 32)}
    if method == "joint_lowbits":
        layer = ResidueProjection(origin, moments)
    elif method in ("shared_866", "shared_tied_w8"):
        layer = SharedProjection(origin, moments)
        scheme = {}
    else:
        layer = CompiledProjection(origin)
    before.projection = layer
    after.projection = d.slot((32, 128), method, scheme, fused=False)
    t = nn.Embedding(159, 128, dtype=torch.bfloat16, padding_idx=0).eval().requires_grad_(False)
    before.embed = (
        FrozenVocabulary(t)
        if method in ("compiled_tied_w8", "shared_tied_w8", "compiled_tied_w8_full_w6")
        else t
    )
    with torch.device("meta"):
        s = nn.Embedding(159, 128, dtype=torch.bfloat16, padding_idx=0)
        after.embed = (
            d.ReadyVocabulary(s, False)
            if method in ("compiled_tied_w8", "shared_tied_w8", "compiled_tied_w8_full_w6")
            else s
        )
    if method == "compiled_tied_w8_full_w6":
        from occ_distill.models.full_w6 import SixBitLinear, encode

        bank, step = encode(values[0])
        before.full = SixBitLinear(bank, step, fused=False)
        after.full = SixBitLinear(bank.to("meta"), step.to("meta"), fused=False)
    for m, dev in [(before, "cpu"), (after, "meta")]:
        m.register_buffer(
            "test_rotary", torch.arange(16, device=dev, dtype=torch.float32), persistent=False
        )
        m.alpha = nn.Parameter(torch.ones(2, device=dev, dtype=torch.bfloat16))
        m.eval().requires_grad_(False)
    return before, after


@pytest.mark.parametrize("method", [v[0] for v in ORIGINS.values()])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_save_and_load(tmp_path, method, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    before, template = miniature(method)
    vals = d.tensors(before)
    assert "test_rotary" in vals and "test_rotary" not in before.state_dict()
    assert io.check_tensor_layout(before, d.tensors(template)).keys() == vals.keys()
    path = tmp_path / "model.safetensors"
    meta = io.save_weights(path, before)
    assert meta["count"] == len(vals)
    assert meta["total_bytes"] == d.nbytes(vals)
    assert meta["tensor_sha256"] == io.tensor_hash(vals.items())
    with pytest.raises(ValueError):
        io.save_weights(path, before)
    result = io.assign_weights(path, template, device)
    assert not result.training and not any(p.requires_grad for p in result.parameters())
    assert all(v.device.type == device for v in d.tensors(result).values())
    assert io.tensor_hash(d.tensors(result).items()) == meta["tensor_sha256"]
    assert torch.equal(before.test_rotary, result.test_rotary.cpu())
    for i in [0, 1, 2]:
        assert torch.equal(before.projection.effective(i), result.projection.effective(i).cpu())
    if method == "compiled_tied_w8_full_w6":
        x = torch.randn(3, 128).bfloat16()
        assert torch.equal(before.full.effective(), result.full.effective().cpu())
        torch.testing.assert_close(
            before.full(x), result.full(x.to(device)).cpu(), atol=0.1, rtol=0.01
        )
    ids = torch.tensor([0, 5, 158])
    assert torch.equal(before.embed(ids), result.embed(ids.to(device)).cpu())
    if method in ("compiled_tied_w8", "shared_tied_w8", "compiled_tied_w8_full_w6"):
        x = torch.randn(3, 128).bfloat16().to(device)
        assert torch.equal(before.embed.to(device).project(x), result.embed.project(x))
    with pytest.raises(ValueError):
        io.assign_weights(path, result, device)


def test_refuse_inconsistent_export(tmp_path):
    before, target = miniature("shared_866")
    with pytest.raises(ValueError):
        io.save_weights(tmp_path / "train", before.train())
    before.eval()
    before.test_rotary[5] = float("nan")
    with pytest.raises(ValueError):
        io.save_weights(tmp_path / "nan", before)
    before.test_rotary[5] = 5
    with pytest.raises(ValueError):
        io.check_tensor_layout(before, {})
    for j, bad in enumerate([torch.zeros(3), torch.zeros(16, dtype=torch.int32), None]):
        path = tmp_path / f"{j}.safetensors"
        raw = d.tensors(before)
        if bad is None:
            del raw["test_rotary"]
        else:
            raw["test_rotary"] = bad
        save_file(raw, path, metadata=dict(format=io.FORMAT))
        with pytest.raises(ValueError):
            io.assign_weights(path, deepcopy(target), "cpu")
    with pytest.raises(ValueError):
        io.verify_files(tmp_path, "a" * 64)
    with pytest.raises(ValueError):
        d.slot((16, 48), "shared_866", {}, fused=False)


def test_sizes_and_cache_metadata():
    mode, size = ORIGINS[45]
    receipt = dict(
        before=BEFORE,
        after=size,
        saved=BEFORE - size,
        treatment=mode,
        core_sha256="b" * 64,
        offsets_sha256="c" * 64,
        calibration_sha256="d" * 64,
    )
    files = dict.fromkeys(io.FILES, "4" * 64)
    files["tokenizer.json"] = io.TOKENIZER
    meta = dict(
        version=io.FORMAT,
        parent=io.PARENT,
        base=io.CONFIG,
        frozen=dict(origin=45, config_sha256="e" * 64, receipt=receipt),
        cache="prefix",
        prefill=256,
        selection="1" * 64,
        vocab=dict(size=248320, eos=248044, pad=248043),
        total_bytes=size,
        count=436,
        tensor_sha256="a" * 64,
        files=files,
    )
    io.validate_meta(meta)
    for k, v in dict(
        parent="a" * 64,
        version="oops",
        prefill=2048,
        cache="invalid",
        selection=".",
        total_bytes=size + 1,
        files={"../model": "4" * 64},
        count=0,
    ).items():
        with pytest.raises(ValueError):
            io.validate_meta(dict(meta, **{k: v}))


def test_proof_rejects_digest_and_token_changes():
    from occ_distill.evaluation.package_probe import STEPS, WIDTHS, compare

    items = [
        dict(lengths=list(lens), sequence=[[i] * len(lens) for i in range(STEPS)], logits="b" * 64)
        for lens in WIDTHS
    ]
    base = dict(
        phase="write",
        device="H100",
        torch="test",
        libraries={"cuda": "test"},
        weights=1024,
        loaded=2048,
        peak=3072,
        live=1152,
        sec=1.2,
        trace=items,
        manifest="c" * 64,
        tensor_sha256="d" * 64,
    )
    new = dict(base, phase="load", peak=1450, loaded=1440)
    assert compare(base, new) == dict(
        same_logits=True, same_tokens=True, peak_saved=1622, sequences=12, tokens=288
    )
    for k, v in dict(
        weights=1023,
        device="different",
        libraries={"cuda": "unknown"},
        tensor_sha256="a" * 64,
        manifest="a" * 64,
        live=3072,
        phase="write",
    ).items():
        with pytest.raises(ValueError):
            compare(base, dict(new, **{k: v}))
    for k in ("lengths", "sequence", "logits"):
        x = deepcopy(new)
        if k == "logits":
            x["trace"][1][k] = "c" * 64
        elif k == "lengths":
            x["trace"][1][k][0] += 1
        else:
            x["trace"][1][k][5][1] += 1
        with pytest.raises(ValueError):
            compare(base, x)


def test_inference_mode_roundtrip(tmp_path):
    with torch.inference_mode():
        src, dest = miniature("joint_lowbits")
        path = tmp_path / "f.safetensors"
        info = io.save_weights(path, src)
        io.assign_weights(path, dest, "cpu")
        assert io.tensor_hash(d.tensors(dest).items()) == info["tensor_sha256"]
