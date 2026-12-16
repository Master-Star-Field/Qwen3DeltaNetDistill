from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from occ_distill.models import rank_variants as m
from occ_distill.training import variant_fit as trainer


@pytest.mark.parametrize("arm", ["B", "C"])
def test_gain_identity_learning_and_equation(arm):
    torch.manual_seed(912)
    x = torch.randn(11, 7)
    base = m.rank.RankMap([torch.randn(13, 7) for _ in range(3)], torch.ones(3, 7), "rms", 4, 42)
    model = m.ResidualMap(base, arm)
    for d in range(3):
        torch.testing.assert_close(model(x, depth=d), base(x, depth=d), rtol=0, atol=0)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    sum(model(x, depth=d).square().mean() for d in range(3)).backward()
    assert model.gain.grad.abs().sum(1).min() > 0
    opt.step()
    for i in range(2):
        u = F.linear(x, base.weight)
        z = F.linear(x, base.right[i])
        r = F.linear(z, base.left[i])
        a = model.gain[i]
        expected = (
            u + F.linear(z + a * F.silu(z), base.left[i])
            if arm == "B"
            else u + r + a * u * r.tanh()
        )
        torch.testing.assert_close(model(x, depth=i + 1), expected)
        assert not torch.equal(expected, base(x, depth=i + 1))


def test_matched_ffn_is_exact_before_rank_reduction():
    torch.manual_seed(932)
    n = 21
    x = torch.randn(37, 6)
    g, u, d = torch.randn(n, 6), torch.randn(n, 6), torch.randn(6, n)

    def f(g, u):
        return F.silu(F.linear(x, g)) * F.linear(x, u)

    h = f(g, u)
    p = torch.randperm(n)
    perm, pre, post = m.match(h.T, h[:, p].T, tile=4)
    assert post > pre and torch.equal(p[perm], torch.arange(n))
    seq = [w[p] for w in (g, u)] + [d[:, p]]
    a, b, c = [m.aligned(w, torch.ones(w.size(1)), perm, i == 2)[0] for i, w in enumerate(seq)]
    torch.testing.assert_close(F.linear(f(a, b), c), F.linear(h, d))
    w, e = m.aligned(seq[2], h[:, p].square().sum(0), perm, True)
    torch.testing.assert_close(e, h.square().sum(0))
    torch.testing.assert_close(w, d)
    bad = torch.zeros(18, 9)
    q, _, _ = m.match(bad, bad, candidates=2)
    assert q.unique().numel() == 18


def test_new_budgets_and_controls():
    for path in trainer.PLANS:
        cfg = trainer.base.read(Path("configs/distillation") / (path + ".json"))
        spec = trainer.validate(cfg)
        assert spec["control"] == 86
        for mode in spec["arms"]:
            assert m.cost(mode)["estimated_bytes"] <= m.rank.TARGET
        cfg["joint"]["schedule"]["epochs"] = 2
        with pytest.raises(ValueError):
            trainer.validate(cfg)
