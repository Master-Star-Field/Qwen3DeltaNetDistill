import json
from types import SimpleNamespace
from pathlib import Path

import pytest
from occ_distill.training import table_probe as reference
from occ_distill.training import covariance_probe as p

import torch
from torch import nn


class Layer(nn.Linear):
    def forward(self, x, *, depth):
        return super().forward(x)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
        ),
    ],
)
def test_internal_sample_activations_and_fixed_packets(device):
    g = torch.Generator().manual_seed(4103)
    layer = Layer(128, 24).to(device)
    data = [torch.randn(p.TOKENS, 128, generator=g).to(device) for _ in range(3)]
    data[2][:, 32:] += data[2][:, :24].repeat(1, 4)
    name = "a"

    def run():
        for d, j in enumerate(data):
            for x in j.split(251):
                layer(x, depth=d)
        return "scores"

    ref, energy, grams = p.collect([(name, layer)], p.TOKENS, run)
    assert ref == "scores" and set(grams) == {("a", 1), ("a", 2)} and not layer._forward_pre_hooks
    for j in (1, 2):
        assert torch.equal(grams[name, j], grams[name, j].T)
        assert torch.allclose(grams[name, j], data[j].T @ data[j], atol=0.04, rtol=1.0e-4)
    mats = [torch.randn(24, 128, generator=g).to(device, dtype=torch.bfloat16) for j in range(3)]
    for x in mats[1:]:
        x[:, ::64] = mats[0][:, ::64]
    src = SimpleNamespace(effective=lambda d: mats[d])
    base, _ = reference.reencode(src, energy[name], "matched")
    seeds = None
    for mode in p.MODES:
        actual, r = p.reencode(src, energy[name], grams, name, mode)
        assert r["shape"] == [24, 128]
        assert [x["depth"] for x in r["visits"]] == [1, 2]
        stamp = [(x["source"], x["control"]) for x in r["visits"]]
        if mode == "matched":
            seeds = stamp
            for k, v in base.named_buffers():
                assert torch.equal(v, getattr(actual, k))
        else:
            assert seeds == stamp and all(x["before"] >= x["after"] for x in r["visits"])
        for x in r["visits"]:
            assert len(x["control"]) == 64 and len(x["codes"]) == 64
            assert x["bytes"] * 2 == reference.size(24 * 128, 1, "matched")
            if mode == "oas":
                assert 0 <= x["alpha"] <= 1 and x["observations"] == p.TOKENS
    with pytest.raises(ValueError):
        p.reencode(src, energy[name], grams, name, "full")


def test_capture_cleans_up_even_on_failures():
    m = Layer(64, 8)

    def bad():
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError):
        p.collect([("b", m)], 2, bad)
    assert not m._forward_pre_hooks
    with pytest.raises(ValueError):
        p.collect([("b", m)], 2, lambda: m(torch.ones(2, 64), depth=1))
    with pytest.raises(ValueError):
        p.collect([("b", m)], 2, lambda: m(torch.ones(2, 64), depth=3))
    with pytest.raises(ValueError):
        p.collect([("b", m), ("b", m)], 2, lambda: None)
    assert not m._forward_pre_hooks


def test_study_parameters():
    folder = Path(__file__).parents[2] / "configs/distillation"
    cfg = json.loads((folder / "covariance_probe.json").read_text())
    p.validate(cfg)
    assert {k: v for k, v in cfg.items() if k != "covariance"} == json.loads(
        (folder / "table_probe.json").read_text()
    )
    for k in cfg["covariance"]:
        altered = dict(cfg, covariance=dict(cfg["covariance"], **{k: None}))
        with pytest.raises(ValueError):
            p.validate(altered)
