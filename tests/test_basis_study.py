from pathlib import Path

import pytest
import torch

from occ_distill.models import shared_basis as b
from occ_distill.training import basis_study as exp


def test_protocol():
    assert exp.PLAN == exp.base.read(Path("configs/distillation/basis_study.json"))["basis_study"]
    assert [b.budget(k, r)["estimated_bytes"] for k, r in b.RANKS.items()] == [
        2753591584,
        2750806304,
        2767812896,
        2763405600,
        2770041120,
        2763340064,
    ]
    for k, r in b.RANKS.items():
        assert (
            b.budget(k, r)["estimated_bytes"]
            <= b.rank.TARGET
            < b.budget(k, r + 16)["estimated_bytes"]
        )


@pytest.mark.parametrize("shape", [(12, 8), (8, 12)])
@pytest.mark.parametrize("mode", b.RANKS)
def test_shared_parameters_gradients_and_rank(mode, shape):
    torch.manual_seed(7)
    a, c = shape
    groups = b.pools(mode)
    assert sorted(pair for g in groups for pair in g) == [(i, j) for i in range(8) for j in (1, 2)]
    ws = [torch.randn(a, c) for _ in groups[0]]
    r = 3
    mats = b.factorize(ws, mode, r, 9)
    x = torch.randn(44, c)
    for m in mats:
        assert torch.linalg.matrix_rank(m.dense()) <= 3
        torch.testing.assert_close(m(x), x @ m.dense().T, rtol=2e-5, atol=2e-6)
    if mode != "private":
        if mode in ("both", "pair", "phase"):
            assert mats[0].u is mats[1].u and mats[0].v is mats[1].v
            assert mats[0].c is not mats[1].c
        else:
            assert (mats[0].u is mats[1].u) == ((a < c) == (mode == "hidden"))
            assert (mats[0].v is mats[1].v) == ((a > c) == (mode == "hidden"))
        common = mats[0].u if mats[0].u is mats[1].u else mats[0].v
        grad = [torch.autograd.grad(m(x).sum(), common)[0] for m in mats]
        sum(m(x).sum() for m in mats).backward()
        torch.testing.assert_close(common.grad, sum(grad), atol=1e-4, rtol=1e-5)


def test_matching_true_bases_and_batched_inference():
    torch.manual_seed(912)
    u, v = torch.randn(12, 2), torch.randn(9, 2)
    mats = [u @ torch.randn(2, 2) @ v.T for _ in range(4)]
    fs = b.factorize(mats, "both", 2, 4)
    for m, f in zip(mats, fs, strict=True):
        torch.testing.assert_close(f.dense(), m, atol=5e-5, rtol=1e-4)
    core = b.Map(torch.randn_like(mats[0]))
    core.visits["1"] = fs[0]
    x = torch.randn(2, 3, 9)
    torch.testing.assert_close(
        core(x, depth=1), x @ (core.weight + mats[0]).T, atol=1e-4, rtol=1e-4
    )
