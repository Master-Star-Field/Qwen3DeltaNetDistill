"""Exercise an actual multi-chunk loss and cached dispatch with small CPU modules."""

import sys
import types

import pytest
import torch
from torch import nn

from occ_distill.models import elastic_routes as routes
from occ_distill.training import elastic_depth as trainer


class Cache:
    def __init__(self):
        self.recurrent = {}
        self.kv = {}

    def detach(self):
        for group in (self.kv, self.recurrent):
            for i, tensor in group.items():
                group[i] = tensor.detach()


class Cell(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.layer_idx = 4 * g
        self.gates = nn.ModuleList()
        self.input_mix = nn.Parameter(torch.zeros(2))
        self.w = nn.Parameter(torch.full((3,), 0.025))

    def _iterate(self, h, d, state, valid, scan):
        idx = self.layer_idx + d
        prior = state.recurrent.get(idx, torch.zeros_like(h[:, :1]))
        state.recurrent[idx] = h[:, -1:]
        delta = torch.cat([prior, h[:, :-1]], dim=1)
        return h + delta * self.w[d].to(h.dtype)


def attention(layer, h, state, *args):
    prior = state.kv.get(layer.idx, torch.zeros_like(h[:, :1]))
    state.kv[layer.idx] = h[:, -1:]
    return h + 0.1 * layer(torch.cat([prior, h[:, :-1]], dim=1))


def mini(monkeypatch):
    torch.manual_seed(816)
    blocks = types.ModuleType("occ_distill.models.blocks")
    blocks.State = Cache
    blocks.block_forward = attention
    blocks.gdn_forward = None
    monkeypatch.setitem(sys.modules, blocks.__name__, blocks)
    monkeypatch.setattr(trainer.network, "geometry", lambda *args: (None,) * 4)
    teacher = nn.Module()
    teacher.layers = nn.ModuleList(nn.Linear(8, 8) for _ in range(32))
    for idx, layer in enumerate(teacher.layers):
        layer.idx = idx
    teacher.embed_tokens = nn.Embedding(33, 8)
    teacher.norm = nn.Identity()
    teacher.requires_grad_(False)
    cells = nn.ModuleList(nn.ModuleList([Cell(g)]) for g in range(8))
    return teacher, routes.ElasticStudent(teacher, cells, 3)


@pytest.mark.parametrize("route", routes.SKIPS)
def test_two_chunks_and_first_decode(monkeypatch, route):
    teacher, model = mini(monkeypatch)
    ids = torch.randint(0, 33, (1, 521))
    names = ("full", "twenty") if route == "full" else ("full", route)
    fit = dict(
        weight=torch.zeros(17, 2),
        bias=torch.full((2,), 1.0 if route == "full" else 0.0),
        margin=torch.zeros(2),
    )
    ref = Cache()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        inputs = ids[0, :-1].tolist()
        out, choice, state = trainer.adaptive_prefill(teacher, model, inputs, names, fit)
        assert choice == route
        for chunk in (ids[:, :512], ids[:, 512:-1]):
            direct = model(chunk, None, None, None, ref, route)[0]
        assert set(state.recurrent) == set(ref.recurrent)
        assert set(state.kv) == set(ref.kv)
        torch.testing.assert_close(out, direct, rtol=0, atol=0)
        a = model(ids[:, -1:], None, None, None, state, choice)[0]
        b = model(ids[:, -1:], None, None, None, ref, route)[0]
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("route", routes.SKIPS)
def test_chunk_with_no_final_label(monkeypatch, route):
    teacher, model = mini(monkeypatch)
    ids = torch.randint(0, 33, (1, 513))
    chunks = []
    for start, end in ((0, 512), (512, 513)):
        n = end - start
        labels = ids[:, start + 1 : end + 1]
        target = torch.randn(1, n, 8).bfloat16()
        chunks.append(
            trainer.network.Chunk(
                ids[:, start:end],
                labels,
                (),
                (target,) * 8,
                (),
                target,
                torch.ones_like(labels).bool(),
            )
        )
    with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=False):
        fit, _ = trainer.step_loss(teacher, model, chunks, route, True)
        trainer.tied.verify_grads(model.parts(), route not in ("full", "bypass"))
        result, features = trainer.step_loss(teacher, model, chunks, route, False, prompt=513)
    assert features.shape == (17,)
    for k in ("kl", "ce", "hidden_nmse"):
        assert result[k] == pytest.approx(fit[k])
    assert result["assistant_ce"] == pytest.approx(result["ce"], rel=1e-4)
    assert torch.isfinite(torch.tensor(list(fit.values()))).all()
