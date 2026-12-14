import sys
import types
from collections import Counter
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models import train_depth as m
from occ_distill.training import train_depth as run


def test_route_budget():
    cfg = run.base.read(Path("configs/distillation/train_depth.json"))
    run.validate(cfg)
    routes = m.plan(run.PLAN["seed"])
    assert len(routes) == 768 and routes[0] and routes == m.plan(run.PLAN["seed"])
    assert Counter(map(len, routes)) == {0: 192, 1: 384, 2: 192}
    assert set(Counter(r for row in routes for r in row).values()) == {48}
    assert all(len(m.route_map(row)) == len(row) for row in routes)
    with pytest.raises(ValueError):
        m.route_map(((2, 1), (2, 2)))


def test_tied_analytic_backward_matches_full_autograd():
    torch.manual_seed(77)
    w = nn.Parameter(torch.randn(33, 8))
    ids = torch.tensor([[3, 4, 0, 9, 10, 12]])
    hidden = F.embedding(ids, w)
    r = torch.randn_like(hidden)
    tw = torch.randn_like(w)
    labels = ids[:, 1:]
    y, grad, kl, ce = m.logits_with_tied_head(hidden, r, w, tw, labels, 5, tile=2)
    y.backward(grad)
    got = w.grad.clone()
    w.grad = None
    logp = F.linear(r[0, :5], tw).log_softmax(-1)
    logq = F.linear(F.embedding(ids, w)[0, :5], w).log_softmax(-1)
    loss = (logp.exp() * (logp - logq)).sum() / 5
    loss.backward()
    torch.testing.assert_close(w.grad, got, atol=2e-6, rtol=2e-5)
    assert kl == pytest.approx(loss.item(), rel=1e-5)
    assert ce == pytest.approx(F.nll_loss(logq, labels[0]).item(), rel=1e-5)


class Block(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.gates = nn.ModuleList()
        self.layer_idx = 4 * g
        self.input_mix = nn.Parameter(torch.zeros(2))
        self.w = nn.Parameter(torch.tensor([0.03] * 3))

    def _iterate(self, h, d, state, valid, scan):
        state.recurrent[self.layer_idx + d] = d
        return h + h * self.w[d].to(h.dtype)


def test_unfrozen_network_and_disjoint_cache(monkeypatch):
    empty = types.SimpleNamespace
    simulated = types.ModuleType("occ_distill.models.blocks")
    simulated.gdn_forward = None
    simulated.block_forward = lambda layer, h, *args: layer(h.float()).bfloat16()
    monkeypatch.setitem(sys.modules, "occ_distill.models.blocks", simulated)
    teacher = nn.Module()
    teacher.layers = nn.ModuleList(nn.Linear(6, 6) for _ in range(32))
    teacher.embed_tokens = nn.Embedding(33, 6)
    teacher.norm = nn.Identity()
    teacher.requires_grad_(False)
    cells = nn.ModuleList(nn.ModuleList([Block(g)]) for g in range(8)).requires_grad_(False)
    net = m.DepthStudent(teacher, cells, rank=3)
    ids = torch.tensor([[17, 0, 12, 4]])
    a, b = empty(recurrent={}), empty(recurrent={})
    with torch.no_grad():
        _, _, refs = net(ids, None, None, None, a, m.DOUBLE, capture=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out, _, pred = net(ids, None, None, None, b, m.DOUBLE)
    assert len(a.recurrent) == 24 and len(b.recurrent) == 22
    assert set(pred) == set(refs) == {5, 6}
    loss = out.float().square().mean() + sum((pred[j] - refs[j]).square().mean() for j in refs)
    loss.backward()
    m.verify_grads(net.parts(), True)
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.requires_grad for p in net.parameters())
    assert net.groups[0][0].w.grad is not None
    assert net.embedding.weight.grad.abs().max() > 0
