import types

import pytest
import torch
from torch.nn.functional import normalize

from occ_distill.models import matched_memory as m
from occ_distill.models import memory_variants as prior


def delta(q, k, v, g, beta, initial):
    q, k = [normalize(a, dim=-1).repeat_interleave(2, dim=2) for a in (q, k)]
    b, t, h, d = k.shape
    s = k.new_zeros(b, h, d, v.shape[-1]) if initial is None else initial
    results = []
    for i in range(t):
        key = k[:, i]
        s = s * g[:, i, :, None, None].exp()
        err = v[:, i] - (key.unsqueeze(-2) @ s).squeeze(-2)
        s = s + beta[:, i, :, None, None] * key.unsqueeze(-1) * err.unsqueeze(-2)
        results.append((q[:, i].unsqueeze(-2) @ s).squeeze(-2) / d**0.5)
    return torch.stack(results, 1), s


def inputs(t=13):
    return [
        (
            torch.randn(1, t, 4, 8),
            torch.randn(1, t, 4, 8),
            torch.randn(1, t, 8, 8),
            -torch.rand(1, t, 8),
            torch.rand(1, t, 8),
        )
        for _ in range(3)
    ]


def apply(bank, seq, state, a, b):
    memory = {}
    return [
        bank.apply_heads(i, i, tuple(v[:, a:b] for v in row), state, memory, delta)
        for i, row in enumerate(seq)
    ]


@pytest.mark.parametrize("mode", ["private", "transport", "refine", "basis"])
def test_chunked_state_and_gradients(mode):
    torch.manual_seed(2026)
    bank = (
        m.Basis(torch.eye(8)[:, :4], 1)
        if mode == "basis"
        else m.Matched(mode, [1, 2], [2, 3], 3, 8)
    )
    seq = inputs()
    cache = {}
    base = apply(bank, seq, {}, 0, 13)
    left = apply(bank, seq, cache, 0, 5)
    right = apply(bank, seq, cache, 5, 13)
    for i, v in enumerate(base):
        torch.testing.assert_close(v, torch.cat((left[i], right[i]), 1))
        raw, _ = delta(*seq[i], None)
        if not i:
            torch.testing.assert_close(v, raw)
        elif mode == "basis":
            torch.testing.assert_close(v[..., :4], raw[..., :4])
            assert cache[i].shape[-1] == 4
        else:
            torch.testing.assert_close(prior.without(v, i, 2), prior.without(raw, i, 2))
            assert cache[i].shape[-2:] == (8, 8) and cache[i].shape[1] == 6
    sum(v.square().mean() for v in base).backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
        for key, p in bank.named_parameters()
        if not key.endswith(".scale")
    )
    for row in seq:
        for x in row:
            x[:, 5:] = torch.rand_like(x[:, 5:])
    for x, y in zip(base, apply(bank, seq, {}, 0, 13), strict=True):
        torch.testing.assert_close(x[:, :5], y[:, :5])


def test_cka_distinct_donors():
    torch.manual_seed(107)
    x = torch.randn(1, 78, 8, 8)
    obs = m.Alignment([[1, 2]])
    for a, b in [(0, 28), (28, 78)]:
        memory = {}
        obs.observe(0, x[:, a:b], memory)
        for d, origin in ((1, 3), (2, 0)):
            v = torch.randn_like(x[:, a:b])
            v[:, :, 2 * d : 2 * d + 2] = x[:, a:b, 2 * origin : 2 * origin + 2] * 3 + 5
            obs.observe(d, v, memory)
    pairs, scores, basis, captured = obs.fit(4)
    assert pairs == [[3, 0]]
    assert min(max(r) for r in scores.values()) == pytest.approx(1, abs=1e-4)
    torch.testing.assert_close(basis.T @ basis, torch.eye(4))
    assert 0.5 < captured <= 1


def test_refinement_isolation():
    torch.manual_seed(3)
    x = inputs()
    bank = m.Matched("refine", [0, 3], [1, 2], 3, 8)
    a = apply(bank, x, {}, 0, 13)
    x[1][2][:, :, :2] = 1000
    b = apply(bank, x, {}, 0, 13)
    assert not torch.allclose(a[1], b[1])
    torch.testing.assert_close(a[2], b[2])
    assert m.savings("private") == 1572864 and m.savings("basis") == 16 * 2**20


@pytest.mark.parametrize("mode", ["private", "transport", "refine", "basis"])
def test_complete_scan_and_scale(mode):
    torch.manual_seed(1704)
    bank = (
        m.Basis(torch.eye(8)[:, :4], 1)
        if mode == "basis"
        else m.Matched(mode, [1, 2], [2, 3], 3, 8)
    )
    cache = types.SimpleNamespace(conv={}, recurrent={})
    orig = bank.apply_heads
    bank.apply_heads = lambda *args: orig(*args, op=delta)
    hidden = torch.randn(1, 13, 64)
    memory = {}
    for i in range(3):
        view = types.SimpleNamespace(
            layer_idx=i,
            conv_kernel_size=3,
            conv_dim=128,
            conv1d=torch.nn.Conv1d(128, 128, 3, groups=128, bias=False),
            in_proj_qkv=torch.nn.Linear(64, 128),
            in_proj_z=torch.nn.Linear(64, 64),
            in_proj_a=torch.nn.Linear(64, 8),
            in_proj_b=torch.nn.Linear(64, 8),
            A_log=torch.zeros(8),
            dt_bias=torch.ones(8),
            num_k_heads=4,
            num_v_heads=8,
            head_k_dim=8,
            head_v_dim=8,
            key_dim=32,
            value_dim=64,
            norm=lambda out, z: normalize(out, dim=-1) * z,
            out_proj=torch.nn.Linear(64, 64),
        )
        hidden = hidden + prior.scan(
            0 if mode == "basis" else i, bank, memory, view, hidden, cache, None
        )
    hidden.square().mean().backward()
    for name, p in bank.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max() > 0, name
