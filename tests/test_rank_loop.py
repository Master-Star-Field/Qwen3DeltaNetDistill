import copy
import itertools
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models import rank_loop as rank
from occ_distill.training import rank_probe as study


def test_preregistered():
    config = study.base.read(Path("configs/distillation/rank_probe.json"))
    study.validate(config)
    sizes = [rank.storage(k, v or 1)["estimated_bytes"] for k, v in study.MODES.items()]
    assert sizes == [2753591584, 2753591584, 2723182880, 2754812192]
    assert rank.storage("rms", 272)["estimated_bytes"] > rank.TARGET
    bad = copy.deepcopy(config)
    bad["rank_probe"]["modes"]["raw"] = 1024
    with pytest.raises(ValueError):
        study.validate(bad)
    assert sorted(study.order(32, 2, 11)) == list(range(32))


def test_balanced_retrieves_true_rank_and_handles_null():
    torch.manual_seed(7)
    delta = torch.randn(12, 3) @ torch.randn(3, 10)
    moment = torch.arange(10).float()
    b, a = rank.balanced_factors(delta, moment, 3, 44)
    torch.testing.assert_close(b @ a, delta, rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(b.norm(dim=0), a.norm(dim=1))
    b, a = rank.balanced_factors(0 * delta, 0 * moment, 3, 45)
    assert (b @ a).abs().sum() == 0
    with pytest.raises(ValueError):
        rank.balanced_factors(delta, -moment, 3, 46)


def test_weighted_fit_prefers_active_channels():
    delta = torch.diag(torch.tensor([1.0, 4.0, 0.2]))
    norm = torch.tensor([100.0, 1.0, 1.0])

    def error(m):
        b, a = rank.balanced_factors(delta, m, 1, 7)
        return ((delta - b @ a).square() * norm).sum()

    assert error(norm) < error(torch.ones_like(norm))


@pytest.mark.parametrize("mode", ["rms", "raw", "mean"])
def test_joint_rank_constraint_no_resident_offsets(mode):
    torch.manual_seed(411)
    weights = [torch.randn(12, 8) for _ in range(3)]
    before = [w.clone() for w in weights]
    m = rank.RankMap(weights, torch.ones(3, 8), mode, 2, 99)
    assert not list(m.buffers())
    x = torch.randn(18, 8)
    optimizer = torch.optim.AdamW(m.parameters(), lr=0.005)
    for _ in range(2):
        optimizer.zero_grad()
        y = [m(x, depth=i) for i in range(3)]
        loss = sum(v.square().mean() for v in y)
        loss.backward()
        assert all(t.grad is not None and t.grad.abs().max() > 0 for t in m.parameters())
        optimizer.step()
        for i in range(3):
            idx = i - m.start
            delta = m.left[idx] @ m.right[idx] if idx >= 0 else torch.zeros_like(m.weight)
            assert torch.linalg.matrix_rank(delta) <= 2
            torch.testing.assert_close(
                m(x, depth=i), F.linear(x, m.weight + delta), atol=2e-6, rtol=2e-5
            )
    for a, b in zip(weights, before, strict=True):
        assert torch.equal(a, b)


def test_neuron_slicing_matches_mask_and_diagonal_scaling():
    torch.manual_seed(33)
    ws = [torch.randn(9, 8) for _ in range(3)]
    down = [torch.randn(8, 9) for _ in range(3)]
    keep = [rank.keep_ffn(w, torch.arange(9).float(), 5) for w in down]
    gate = rank.SlimMap(ws, keep, 0)
    out = rank.SlimMap(down, keep, 1)
    scale = rank.ScaleMap(ws)
    x = torch.randn(17, 8)
    for depth in range(3):
        masked = F.silu(F.linear(x, ws[depth]))
        masked[:, list(set(range(9)) - set(keep[depth].tolist()))] = 0
        torch.testing.assert_close(
            out(F.silu(gate(x, depth=depth)), depth=depth), F.linear(masked, down[depth])
        )
        torch.testing.assert_close(scale(x, depth=depth), F.linear(x, sum(ws) / 3))


class Fake(nn.Module):
    def __init__(self, index):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(8)
        self.post_attention_layernorm = nn.LayerNorm(8)
        a = self.linear_attn = nn.Module()
        a.layer_idx = index
        a.in_proj_a = nn.Linear(8, 1)
        a.in_proj_b = nn.Linear(8, 1)
        a.conv1d = nn.Conv1d(24, 24, 3, groups=24)
        a.norm = nn.Identity()
        a.A_log = torch.ones(1)
        a.dt_bias = torch.zeros(1)
        a.conv_dim, a.conv_kernel_size, a.key_dim, a.value_dim = 24, 3, 8, 8
        a.num_k_heads, a.head_k_dim, a.num_v_heads, a.head_v_dim = 1, 8, 1, 8
        a.in_proj_qkv = nn.Linear(8, 24, bias=False)
        a.in_proj_z = nn.Linear(8, 8, bias=False)
        a.out_proj = nn.Linear(8, 8, bias=False)
        self.mlp = nn.Module()
        self.mlp.up_proj = nn.Linear(8, 12, bias=False)
        self.mlp.gate_proj = nn.Linear(8, 12, bias=False)
        self.mlp.down_proj = nn.Linear(12, 8, bias=False)


def simple_scan(view, x, cache, attention_mask):
    q, k, v = view.in_proj_qkv(x).chunk(3, -1)
    return view.out_proj((q * k + v) * view.in_proj_z(x))


@pytest.mark.parametrize("mode", rank.DESIGNS)
def test_complete_cell_and_causality(mode):
    torch.manual_seed(33)
    teacher = nn.Module()
    teacher.layers = nn.ModuleList(Fake(i) for i in range(3))
    with rank.Moments(teacher) as moments:
        for i, p in itertools.product(range(3), rank.PROJECTIONS):
            proj = teacher.layers[i].get_submodule(p)
            proj(torch.randn(1, 8, proj.in_features))
    assert len(moments) == 18
    assert all(not m._forward_pre_hooks for m in teacher.modules())
    m = rank.CompactCell(teacher.layers, moments, mode, 2, 8, 66)
    x = torch.randn(1, 10, 8)
    y = m.loop(x, None, None, simple_scan)
    torch.testing.assert_close(y[:, :5], m.loop(x[:, :5], None, None, simple_scan))
    y.square().sum().backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
