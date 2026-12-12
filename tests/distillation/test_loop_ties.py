import copy
import json
from pathlib import Path
from dataclasses import replace

import pytest
from occ_distill.models.loop_ties import encode, importance
from occ_distill.models.loop_delta import LoopLinear
from occ_distill.training.tie_probe import TAGS, choice, validate, pass_gate, calibration

import torch


def tiny(device="cpu", n=5, k=128):
    torch.manual_seed(4764)
    layer = torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16, device=device)
    x = LoopLinear(layer, 64, trainable=False).eval()
    x.fused = False
    x.initialize([torch.randn(n, k, device=device).bfloat16() for _ in range(3)], 1)
    return x, torch.rand(3, k, device=device).square()


def explicit(layer, moments, kind, count):
    """Slow, independent enumeration with a Python list for all 64 choices per row."""
    weights = torch.stack([layer.effective(i).float() for i in range(3)])
    imp = torch.ones_like(moments) if kind == "plain" else 0.1 + 0.9 * moments / moments.mean()
    estimate = (weights * imp[:, None, :]).sum(0) / imp.sum(0)
    center = estimate.bfloat16()
    costs = ((weights - center.float()).square() * imp[:, None, :]).sum(0)
    for i, channel in enumerate(costs):
        for start in range(0, len(channel), 64):
            order = sorted(range(start, start + 64), key=lambda col: float(channel[col]))
            for col in order[:count]:
                weights[:, i, col] = center[i, col]
    return weights


@pytest.mark.parametrize("kind", ["plain", "input"])
@pytest.mark.parametrize("count", [1, 8, 16, 24, 32, 63])
def test_roundtrip(kind, count):
    layer, m = tiny()
    source = copy.deepcopy(layer)
    pack, v = encode(layer, m, kind, count, tile=3)
    repeat, v2 = encode(layer, m, kind, count, tile=10)
    for a, b in zip(pack.tensors(), repeat.tensors(), strict=True):
        assert torch.equal(a, b)
    assert v["shared"] == v2["shared"] >= v["forced"] == 10 * count
    assert pack.bytes() == 5 * 128 * 2 + (4 + 8 + 2 * (64 - count)) * 10
    assert pack.bytes() == sum(t.untyped_storage().nbytes() for t in pack.tensors())
    assert len({t.untyped_storage().data_ptr() for t in pack.tensors()}) == 4
    expected = explicit(layer, m, kind, count)
    for k, item in layer.state_dict().items():
        assert torch.equal(item, source.state_dict()[k])
    pack.restore(source)
    for d in range(3):
        torch.testing.assert_close(source.effective(d).float(), expected[d], atol=1.0e-6, rtol=0.0)


def test_deterministic_sort_and_legacy_ties():
    x, m = tiny()
    x.codes.fill_(1)
    x.weight.zero_()
    x.scales.fill_(1)
    x.codes[:, :, 63::64] = 0
    pack, s = encode(x, m, "plain", 8)
    assert pack.mask[0].tolist() == [127, 0, 0, 0, 0, 0, 0, 128]
    assert s["previous"] == 10 and s["shared"] == 80
    assert torch.all(pack.residual == 1)


def test_shared_initial_zero_cost():
    x, m = tiny()
    x.codes.zero_()
    pack, t = encode(x, m, "input", 32)
    assert t["weighted_error"] == 0 and t["shared"] == t["coordinates"]
    assert torch.equal(pack.dense(), x.codes)


def test_activation_saves_displacement():
    for _ in range(3):
        layer, m = tiny()
        m[:, :20] *= 50
        _, u = encode(layer, m, "input", 16)
        _, p = encode(layer, m, "plain", 16)
        assert u["weighted_error"] < p["weighted_error"] * 0.45


@pytest.mark.parametrize("arg", [-1, 0, 64, True, 32.0])
def test_bad_count(arg):
    layer, m = tiny()
    with pytest.raises(ValueError):
        encode(layer, m, "plain", arg)


@pytest.mark.parametrize("arg", [float("inf"), float("nan"), -1])
def test_bad_moments(arg):
    layer, m = tiny()
    m[0, 0] = arg
    with pytest.raises(ValueError):
        importance(m, "input")


def test_malformed_mask_and_training_rejected():
    layer, m = tiny()
    pack, _ = encode(layer, m, "input", 8)
    with pytest.raises(ValueError):
        replace(pack, mask=pack.mask.int()).dense()
    pack.mask[1, 2] ^= 4
    with pytest.raises(ValueError):
        pack.dense()
    with pytest.raises(ValueError):
        encode(layer.train(), m, "input", 8)
    with pytest.raises(ValueError):
        pack.restore(layer)


def test_calibration_checks_every_visit_and_removes_hooks():
    layer, m = tiny()
    inputs = torch.randn(3, 4, m.size(1)).bfloat16()

    def run():
        for d in range(3):
            layer(inputs[d], depth=d)
        return "ok"

    a, w = calibration([("a", layer)], 4, run)
    assert a == "ok" and not layer._forward_pre_hooks
    torch.testing.assert_close(w["a"], inputs.double().square().mean(1).float())
    with pytest.raises(ValueError):
        calibration([("a", layer)], 5, run)
    assert not layer._forward_pre_hooks


def test_precommitted_decision():
    cfg = json.loads(Path("configs/distillation/tie_probe.json").read_text())
    validate(cfg)
    cfg["tying"]["counts"].append(48)
    with pytest.raises(ValueError):
        validate(cfg)
    base = dict(kl=0.10, ce=3.0, hidden_nmse=0.01)
    rows = [
        dict(
            name=f"{k}-{r}-{n}",
            kind=k,
            region=r,
            count=n,
            saved=(2 * n - 8) * (2 if r == "all" else 1),
            scores=base | dict(kl=0.10 + n * 0.001),
        )
        for k, r, n in TAGS
    ]
    assert choice(base, rows, "plain") == dict(name="plain-all-16", passed_train=True)
    for row in rows:
        row["scores"]["ce"] = 3.2
    assert not choice(base, rows, "input")["passed_train"]
    with pytest.raises(ValueError):
        choice(base, rows[:-1], "input")
    rows[0]["scores"]["kl"] = float("nan")
    assert not pass_gate(base, rows[0]["scores"])
    with pytest.raises(ValueError):
        choice(base, rows, "plain")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_reassembly_and_storage():
    x, m = tiny("cuda", n=273, k=2560)
    for k in ("plain", "input"):
        a, stats = encode(x, m, k, 24, tile=46)
        b, _ = encode(x, m, k, 24, tile=256)
        assert stats["shared"] >= 273 * 2560 * 24 // 64
        assert torch.equal(a.dense(), b.dense())
        assert a.bytes() == sum(t.untyped_storage().nbytes() for t in a.tensors())
        v = copy.deepcopy(x)
        a.restore(v)
        z = torch.randn(3, 1, 1, 2560, device="cuda").bfloat16()
        assert all(torch.isfinite(v(z[d], depth=d)).all() for d in range(3))
