import sys
import types
from collections import Counter
from pathlib import Path

import pytest
import torch
from torch import nn

from occ_distill.models import elastic_routes as routes
from occ_distill.training import elastic_depth as run
from occ_distill.training import elastic_suite as common


def test_profiles():
    for index, name in enumerate(common.FAMILIES, 95):
        c = common.base.read(Path(f"configs/distillation/elastic_{index}.json"))
        assert common.validate(c) == name
        c["elastic"]["number"] = 0
        with pytest.raises(ValueError):
            common.validate(c)
    assert routes.DEPTH == dict(full=24, twenty=20, eighteen=18, sixteen=16, bypass=21, spread=21)
    for name in routes.CASES:
        s = routes.plan(name, 8202, 8123)
        assert s == routes.plan(name, 8202, 8123)
        assert len(s) == 8202 and set(s) == set(routes.CASES[name])
        if name == "late":
            assert s[:5468] == ["twenty"] * 5468
        else:
            assert max(Counter(s).values()) - min(Counter(s).values()) <= 1
    assert all(g >= 2 for row in routes.SKIPS.values() for g, _ in row)


def test_router():
    torch.manual_seed(9)
    x = torch.randn(31, 33)
    costs = torch.rand(31, 3, 2)
    fit = routes.router_fit(x, costs)
    q = routes.risks(x[:3], fit)
    assert q.shape == (3, 3, 2)
    assert routes.choose(q[0], routes.MAIN) == "full"
    assert routes.choose(torch.zeros(3, 2), routes.MAIN) == "sixteen"
    assert (
        routes.choose(torch.tensor([[0.0, 0.0], [0.0, 0.03], [float("nan"), 0.0]]), routes.MAIN)
        == "twenty"
    )
    with pytest.raises(ValueError):
        routes.router_fit(x[:5], costs[:5])
    h = torch.randn(1, 11, 8)
    a = routes.combine([routes.features(h, 7)])
    h[:, 7:] = 934.0
    b = routes.combine([routes.features(h[:, :4], 4), routes.features(h[:, 4:], 3, 4)])
    torch.testing.assert_close(a, b)
    # Check exact LOOCV used for the validation-free margin.
    v = x.double()
    dy = costs.double().flatten(1)
    K = v @ v.T + 1 + 0.25 * torch.eye(len(x))
    err = []
    for i in range(len(x)):
        ix = torch.arange(len(x)) != i
        estimate = K[i, ix] @ torch.linalg.solve(K[ix][:, ix], dy[ix])
        err.append(dy[i] - estimate)
    torch.testing.assert_close(
        fit["margin"], torch.quantile(torch.stack(err), 0.75, dim=0).clamp_min(0).float()
    )


class Cell(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.layer_idx = 4 * g
        self.gates = nn.ModuleList()
        self.input_mix = nn.Parameter(torch.zeros(2))
        self.w = nn.Parameter(torch.full((3,), 0.01))

    def _iterate(self, h, d, state, valid, scan):
        state.recurrent[self.layer_idx + d] = d
        return h + h * self.w[d].to(h.dtype)


def create(monkeypatch):
    sim = types.ModuleType("occ_distill.models.blocks")
    sim.gdn_forward = None
    sim.block_forward = lambda layer, h, *args: layer(h.float()).bfloat16()
    monkeypatch.setitem(sys.modules, "occ_distill.models.blocks", sim)
    teacher = nn.Module()
    teacher.layers = nn.ModuleList(nn.Linear(6, 6) for _ in range(32))
    teacher.embed_tokens = nn.Embedding(33, 6)
    teacher.norm = nn.Identity()
    teacher.requires_grad_(False)
    cells = nn.ModuleList(nn.ModuleList([Cell(g)]) for g in range(8)).requires_grad_(False)
    return routes.ElasticStudent(teacher, cells, 3)


@pytest.mark.parametrize("name", list(routes.SKIPS))
def test_exact_execution_and_shared_prefill(monkeypatch, name):
    torch.manual_seed(3)
    model = create(monkeypatch)
    ids = torch.tensor([[3, 4, 0, 9, 10, 12]])

    def state():
        return types.SimpleNamespace(recurrent={})

    cache = state()
    split = state()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h, outs, values = model(ids, None, None, None, cache, name)
        mid = model(ids, None, None, None, split, "full", stem_only=True)
        other = model(ids, None, None, None, split, name, tail_input=mid)[0]
        _, _, ref = model(ids, None, None, None, state(), name, capture=True)
    torch.testing.assert_close(h, other)
    assert len(outs) == 8 and len(split.recurrent) == len(cache.recurrent) == routes.DEPTH[name]
    assert set(values) == set(ref)
    if name == "bypass":
        with torch.autocast("cpu", dtype=torch.bfloat16):
            torch.testing.assert_close(
                outs[6], model.attention[5](outs[5].float()).bfloat16(), rtol=0, atol=0
            )
    with pytest.raises(ValueError):
        model(ids, None, None, None, cache, "full" if name != "full" else "twenty")
    h.float().square().mean().backward()
    run.tied.verify_grads(model.parts(), name not in ("full", "bypass"))
    assert model.groups[0][0].w.grad is not None
    if name == "bypass":
        assert model.groups[6][0].w.grad is None


def test_rank_budget_and_labels():
    r = run.allocate([1.0, 10.0, 100.0], [20, 20, 20], budget=3 * 20 * 256)
    assert r[0] < r[2] and sum(r) == 3 * 256
    with pytest.raises(ValueError):
        run.allocate([1.0], [2], budget=0)
    d = {
        k: common.pack([dict(kl=i * 0.01, ce=i * 0.003, hidden_nmse=0.1)])
        for i, k in enumerate(routes.MAIN)
    }
    y = run.risk_labels(d, routes.MAIN)
    row = run.routed(d, routes.MAIN, y)
    assert row["choices"] == ["eighteen"]
    assert row["mean_passes"] == 18
