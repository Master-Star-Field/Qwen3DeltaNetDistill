from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from occ_distill.models import memory_variants as m
from occ_distill.training import memory_variants as run


def slow(q, k, v, g, beta, initial):
    q, k = [F.normalize(x, dim=-1).repeat_interleave(2, dim=2) for x in (q, k)]
    b, t, h, d = k.shape
    state = q.new_zeros((b, h, d, v.shape[-1])) if initial is None else initial
    out = []
    for i in range(t):
        state = state * g[:, i, :, None, None].exp()
        key = k[:, i]
        err = v[:, i] - (key.unsqueeze(-2) @ state).squeeze(-2)
        state = state + beta[:, i, :, None, None] * key.unsqueeze(-1) * err.unsqueeze(-2)
        out.append((q[:, i].unsqueeze(-2) @ state).squeeze(-2) / d**0.5)
    return torch.stack(out, dim=1), state


def inputs(t=11):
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


def forward(bank, sequences, states, a, b):
    memory = {}
    return [
        bank.apply_heads(i, i, tuple(z[:, a:b] for z in row), states, memory, slow)
        for i, row in enumerate(sequences)
    ]


@pytest.mark.parametrize("mode", m.MODES)
def test_whole_vs_chunks_and_causal(mode):
    torch.manual_seed(3)
    bank = m.Bank(mode, [1, 3], width=8, rank=3)
    seq = inputs()
    states = {}
    whole = forward(bank, seq, states, 0, 11)
    assert states[0].shape == (1, 8, 8, 8)
    assert states[1].shape == states[2].shape == (1, 6, 8, 8)
    assert len(states) == (5 if mode == "private" else 3)
    cache = {}
    left = forward(bank, seq, cache, 0, 4)
    right = forward(bank, seq, cache, 4, 11)
    for d, actual in enumerate(whole):
        torch.testing.assert_close(torch.cat([left[d], right[d]], 1), actual)
        raw, _ = slow(*seq[d], None)
        if d:
            idx = bank.targets[d - 1]
            torch.testing.assert_close(m.without(raw, idx, 2), m.without(actual, idx, 2))
    sum(x.square().mean() for x in whole).backward()
    for name, p in bank.named_parameters():
        if not name.endswith(".scale"):
            assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
    for row in seq:
        for x in row:
            x[:, 4:] = torch.rand_like(x[:, 4:])
    for x, y in zip(whole, forward(bank, seq, {}, 0, 11), strict=True):
        torch.testing.assert_close(x[:, :4], y[:, :4])


def test_coordinate_transport_vs_explicit_matrix():
    torch.manual_seed(11)
    bank = m.Bank("transport", [1, 2], width=8, rank=3)
    seq = inputs(1)
    states = {}
    out = forward(bank, seq, states, 0, 1)
    query = F.normalize(seq[2][0][:, :, 2:3], dim=-1)
    expected = (query.unsqueeze(-2) @ states[0][:, None, 2:4]).squeeze(-2) / (8**0.5)
    torch.testing.assert_close(out[2][:, :, 4:6], expected)


def test_update_received_by_third_visit():
    torch.manual_seed(212)
    bank = m.Bank("refine", [1, 2], width=8, rank=3)
    seq = inputs()
    initial = forward(bank, seq, {}, 0, 11)
    seq[1][2][:, :, 2:4].zero_()
    changed = forward(bank, seq, {}, 0, 11)
    torch.testing.assert_close(initial[0], changed[0])
    assert not torch.equal(initial[2], changed[2])


def test_plans_and_recurrent_memory():
    run.validate(run.base.read(Path("configs/distillation/memory_variants.json")))
    assert run.recurrent_saved("transport") == run.recurrent_saved("refine") == 2097152
    assert run.recurrent_saved("private") == 1572864
    for reader in m.MODES:
        with pytest.raises(ValueError):
            m.Bank(reader, [16, 3])
