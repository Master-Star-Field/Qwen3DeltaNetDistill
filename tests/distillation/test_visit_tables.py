"""Reference encoding, offsets and cases on the deployed group width."""

import json
from types import SimpleNamespace
from pathlib import Path
from dataclasses import replace

import pytest
from occ_distill.models import visit_tables as v
from occ_distill.training import table_probe as p

import torch
from torch.nn import functional as F

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")),
]


def inputs(device, rows=16, cols=128):
    g = torch.Generator().manual_seed(497)
    core = torch.randn(rows, cols, generator=g).bfloat16()
    target = (core.float() + torch.randn(rows, cols, generator=g) * 0.7).bfloat16()
    target[:, ::64] = core[:, ::64]
    imp = torch.rand(3, cols, generator=g)
    imp[:, 1] *= 60
    return tuple(x.to(device) for x in (core, target, imp))


def reference(x, packet):
    # Independent nibble and selector expansion, including both halves of a byte.
    result = []
    saved = packet.codes.cpu().tolist()
    for i, group in enumerate(x.reshape(-1, 64).float().cpu()):
        tag = (int(packet.index[i // 8]) >> (i % 8)) & 1
        centers = packet.centers[tag].float().cpu()
        picks = [(saved[i][j // 2] >> (4 * (j % 2))) & 15 for j in range(64)]
        result.append((group + float(packet.step[i]) * centers[picks]).bfloat16())
    return torch.stack(result).view_as(x)


@pytest.mark.parametrize("device", DEVICES)
def test_all_byte_values_and_bit_order(device):
    data = torch.arange(256, dtype=torch.uint8, device=device)
    mask = v.selectors(data)
    assert torch.equal(v.bits(mask), data)
    assert mask[8:16].tolist() == [True] + [False] * 7
    a = torch.stack([data % 16, data // 16], 1).view(-1, 64)
    assert torch.equal(v.nibbles(a).flatten(), data)
    assert v.nibbles(a[:, ::2].repeat_interleave(2, dim=1)).numel() == 256


@pytest.mark.parametrize("device", DEVICES)
def test_table_roundtrip_and_storage(device):
    x, y, z = inputs(device)
    enc = v.encode(x, y, z[1])
    out = enc.restore(x)
    assert torch.equal(out.cpu(), reference(x, enc))
    assert torch.equal(x[:, ::64], out[:, ::64])
    assert enc.bytes() * 2 == p.size(x.numel(), 1, "matched")
    assert torch.isfinite(out).all()
    assert (out.float() - y.float()).norm() < 0.18 * (y.float() - x.float()).norm()
    for bad in [
        replace(enc, codes=enc.codes[:-1]),
        replace(enc, step=enc.step.float()),
        replace(enc, index=enc.index.long()),
        replace(enc, centers=enc.centers + 100),
        replace(enc, centers=enc.centers.flip(1)),
        replace(enc, step=-enc.step),
        replace(enc, step=enc.step * float("nan")),
    ]:
        with pytest.raises(ValueError):
            bad.restore(x)


@pytest.mark.parametrize("device", DEVICES)
def test_zero_rows_and_exact_ties(device):
    x, y, z = inputs(device)
    for target in [x, x.clone().zero_()]:
        energy = z[0].zero_()
        restored = v.encode(x, target, energy).restore(x)
        assert torch.isfinite(restored).all()
        if x is target:
            assert torch.equal(restored, x)
    x.zero_()
    y.fill_(1)
    y[:, ::3] = 0
    assert torch.equal(v.encode(x, y, z[1]).restore(x), y)


@pytest.mark.parametrize("name", p.MODES)
def test_reencode_preserves_base_and_all_common_positions(name):
    x, y, z = inputs("cpu")
    layer = SimpleNamespace(effective=lambda k: [x, y, y][k])
    decoded, info = p.reencode(layer, z, name)
    assert info["error"] > 0 and info["total"] > 0
    assert info["bytes"] == p.size(x.numel(), 1, name)
    assert bool(info["packed_bytes"]) == (name in v.MODES)
    inp = x[:5]
    assert torch.equal(decoded(inp, depth=0), F.linear(inp, x))
    assert torch.equal(decoded.w1[:, ::64], x[:, ::64])
    assert torch.equal(decoded.w2[:, ::64], x[:, ::64])
    with pytest.raises(ValueError):
        decoded(inp, depth=3)
    with pytest.raises(ValueError):
        decoded.train()(inp, depth=1)


def test_separate_calibration_uses_later_visits_only():
    x, y, z = inputs("cpu", rows=32)
    layer = SimpleNamespace(effective=lambda d: x if not d else y)
    changed = z.clone()
    changed[1:] = changed[1:].roll(13, 1)
    for mode in v.MODES:
        m, _ = p.reencode(layer, z, mode)
        n, _ = p.reencode(layer, changed, mode)
        assert torch.equal(n.w1, m.w1) == (mode != "matched")
    assert torch.equal(z[0], changed[0])


def test_shifted_initialization_and_order():
    ids = v._sample(9216 * 40)
    assert len(ids) == v.SAMPLES and torch.all(ids[1:] > ids[:-1])
    assert ids.min() >= 0 and ids.max() < 9216 * 40
    assert len(set((ids % 40).tolist())) == 40 and torch.equal(ids, v._sample(9216 * 40))
    assert torch.equal(v._sample(1024), torch.arange(1024))


def test_invalid_inputs():
    x, y, z = inputs("cpu")
    for a, b, w in [
        (x.float(), y, z[1]),
        (x, y[:8], z[1]),
        (x, y, -z[1]),
        (x, y, z[1] * float("nan")),
        (x[:1], y[:1], z[1]),
        (x[:, 1:], y[:, 1:], z[1][1:]),
        (x, y, z),
    ]:
        with pytest.raises(ValueError):
            v.encode(a, b, w)
    with pytest.raises(ValueError):
        v.nibbles(torch.full((8, 64), 16, dtype=torch.uint8))
    with pytest.raises(ValueError):
        v.bits(torch.ones(7, dtype=torch.bool))
    with pytest.raises(ValueError):
        p.size(8, 1, "matched")
    with pytest.raises(ValueError):
        p.size(512, 1, "change")
    with pytest.raises(ValueError):
        p.reencode(SimpleNamespace(effective=lambda k: x), z, "fake")


def test_locked_plan():
    cfg = json.loads(Path("configs/distillation/table_probe.json").read_text())
    p.validate(cfg)
    assert p.size(p.DIM, 48, "matched") == p.DIM + p.DIM // 256 + p.DIM // 16 + 48 * 128
    assert 0.48 < 1 - p.size(p.DIM, 48, "matched") / p.BYTES < 0.49
    cfg["tables"]["iterations"] += 1
    with pytest.raises(ValueError):
        p.validate(cfg)
