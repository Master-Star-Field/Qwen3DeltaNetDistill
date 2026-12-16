import json
from copy import deepcopy
from pathlib import Path
from itertools import permutations

import pytest
from occ_distill.evaluation import ffn_match as a
from occ_distill.evaluation import ffn_probe as b

import torch


def make(width=64, hidden=64, device="cpu"):
    rng = torch.Generator(device=device).manual_seed(941)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, device=device).bfloat16()

    mat = tuple(rand(hidden, width) / 8 for _ in range(3))
    ids = torch.randperm(hidden, device=device, generator=rng) + 1
    ids[::2] *= -1
    return mat, ids, rand(32, width), rand(31, width), rand(48, hidden), rand(29, hidden)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
        ),
    ],
)
def test_exact_reordering(device):
    weights, ids, x, held, fit, test = make(device=device)
    other = a.apply_symmetry(weights, ids)

    def hidden(x):
        return x[:, ids.abs() - 1] * ids.sign().to(x.dtype)

    for act in (x, held):
        torch.testing.assert_close(
            a.apply_ffn(weights, act), a.apply_ffn(other, act), atol=2e-5, rtol=3e-5
        )
    maps, report = a.pair(weights, other, fit, hidden(fit), test, hidden(test))
    assert report["floor"] < 1e-8
    for name in ("activation", "distance"):
        assert report["methods"][name]["held"] == pytest.approx(1.0)
        assert report["methods"][name]["residual"] == 0
        assert all(
            torch.equal(w, v)
            for w, v in zip(weights, a.apply_symmetry(other, maps[name]), strict=True)
        )
    out = a.analyze(
        [weights, other, weights], [fit, hidden(fit), fit], [test, hidden(test), test], [held] * 3
    )
    for name in ("activation", "distance"):
        assert max(out["methods"][name]["relative"].values()) < a.TOLERANCE
    assert out["methods"]["original"]["relative"]["tie_2"] > 0.01
    rep = a.summary([dict(out, layer=4 * i) for i in range(8)])
    assert rep["floor"] < 1e-6 and ["activation", "tie_2"] in rep["eligible"]
    assert ["distance", "int4"] in rep["eligible"]


def test_signs_and_activation_independence():
    w, ids, x, held, fit, test = make(64, 128)
    z = a.apply_symmetry(w, ids)
    seen = a.analyze([w, z, w], [fit] * 3, [test] * 3, [held] * 3)
    unseen = a.analyze([w, z, w], [fit] * 3, [test, -test, test], [held * 2] * 3)
    assert seen["methods"]["activation"]["order"] == unseen["methods"]["activation"]["order"]
    for first, second in zip(seen["alignment"], unseen["alignment"], strict=True):
        for name in a.METHODS:
            assert first["methods"][name]["assignment"] == second["methods"][name]["assignment"]
            assert first["methods"][name]["train"] == second["methods"][name]["train"]
    assert unseen["alignment"][0]["methods"]["activation"]["held"] == pytest.approx(-1)
    assert unseen["alignment"][0]["methods"]["distance"]["residual"] == 0
    assert unseen["methods"]["activation"]["relative"]["tie_8"] > 0
    up_only = (w[0], -w[1], w[2])
    wrong = (-w[0], -w[1], -w[2])
    assert not torch.allclose(a.apply_ffn(w, x), a.apply_ffn(up_only, x))
    assert not torch.allclose(a.apply_ffn(w, x), a.apply_ffn(wrong, x))


def test_relaxation_bruteforce():
    for seed in range(7):
        gen = torch.Generator().manual_seed(seed)
        p, q = [
            tuple(torch.randn(5, 3, generator=gen).double() for _ in range(3)) for _ in range(2)
        ]
        cost, negative = a.match_distances(p, q)
        lower = max(float(cost.min(0).values.sum()), float(cost.min(1).values.sum()))
        vals = []
        for order in permutations(range(5)):
            order = torch.tensor(order)
            row = torch.arange(5)
            ids = (order + 1) * torch.where(negative[row, order], -1, 1)
            exact = a.energy_gap(p, a.apply_symmetry(q, ids))
            assert exact == pytest.approx(float(cost[row, order].sum()), abs=1e-10)
            vals.append(exact)
        idx, _ = a.greedy(cost)
        assert lower <= min(vals) + 1e-9 and min(vals) <= float(cost[row, idx].sum()) + 1e-9


def test_ties_and_rejections():
    p, tail = a.greedy(torch.zeros(128, 128))
    assert tail == 64 and torch.equal(p, torch.arange(128))
    for t in (torch.eye(3)[:2], torch.empty(0, 0), torch.tensor([[torch.inf]])):
        with pytest.raises(ValueError):
            a.greedy(t)
    w, ids, x, _, _, _ = make()
    for bad in (torch.zeros_like(ids), -ids[:-1], ids.float()):
        with pytest.raises(ValueError):
            a.apply_symmetry(w, bad)
    y = x.double()
    orig = y.clone()
    assert a.features(y).shape == y.shape
    assert torch.equal(orig, y)
    assert torch.count_nonzero(a.features(torch.ones(7, 8))) == 0
    with pytest.raises(ValueError):
        a.features(x[:1])
    with pytest.raises(ValueError):
        a.analyze([w, w], [], [], [])
    with pytest.raises(ValueError):
        a.summary([])


def test_group_down_recode_axis():
    w, ids, *_ = make(64, 128)
    other = a.apply_symmetry(w, ids)
    actual = a.quantize(other, w, 4)[-1]
    direct = a.recode(w[-1].T, other[-1].T, 4).T
    assert torch.equal(actual, direct)
    assert not torch.equal(actual, a.recode(w[-1], other[-1], 4))


def test_heldout_data_not_permitted():
    cfg = json.loads(Path("configs/distillation/ffn_probe.json").read_text())
    b.validate(cfg)
    for k in ("calibration", "evaluation", "unseen", "compression"):
        with pytest.raises(ValueError):
            b.validate(dict(cfg, **{k: {}}))
    for k in cfg["ffn_study"]:
        x = deepcopy(cfg)
        x["ffn_study"][k] = None
        with pytest.raises(ValueError):
            b.validate(x)
    for k in ("training.pt", "folder", "channel-selection.json"):
        x = deepcopy(cfg)
        x["models"]["Loop"][k] = "bad"
        with pytest.raises(ValueError):
            b.validate(x)
