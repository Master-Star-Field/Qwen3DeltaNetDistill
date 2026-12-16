"""Compare vocabulary tiling with the mathematical objective on synthetic tensors."""

import numpy as np
import pytest
import torch

from occ_distill.candidate_b.data import collate, denominators, microbatches
from occ_distill.candidate_b.objective import logits_loss, ratios
from occ_distill.candidate_b.protocol import config, lr_factor, route_plan, short_fraction


@pytest.mark.parametrize("tile", [1, 4, 64])
@pytest.mark.parametrize("peer_on", [False, True])
def test_exact_gradient_tile_and_shift(tile, peer_on):
    torch.manual_seed(33)
    loss = config()["loss"]
    z = torch.randn(2, 4, 12, requires_grad=True)
    t = torch.randn_like(z)
    teacher_gold = 2
    t[1, 0, teacher_gold] = 8
    t[0, 1, 3] = 9
    f = torch.randn_like(z) if peer_on else None
    y = torch.tensor([[3, 1, 2, 9], [2, 3, 0, 0]])
    ok = torch.tensor([[True, True, True, True], [True, True, False, False]])
    a = torch.tensor([[False, True, True, True], [True, True, False, False]])
    g = torch.tensor([[False, False, False, False], [True, False, False, False]])
    choices = {"all": [1, 3, 4, 5], "positive": [1, 4]}
    b = dict(labels=y, answers=a, gold=g, choices=[(0, 1, choices)])
    v, stats = logits_loss(z, t, b, ok, (6, 5, 2), loss, f, tile=tile)
    expected = 0.0
    log_probs = z.log_softmax(-1)
    tp = t.log_softmax(-1)
    for i in range(2):
        for j in range(4):
            if (i, j) == (0, 1) or not ok[i, j]:
                continue
            kl = ((tp[i, j] - log_probs[i, j]) * tp[i, j].exp()).sum()
            expected += kl * (0.5 / 6 + int(a[i, j]) * 0.5 / 5)
            if f is not None:
                q = f[i, j].log_softmax(-1)
                expected += 0.25 * (q.exp() * (q - log_probs[i, j])).sum() / 6
    expected += (
        0.25
        / 2
        * (
            -log_probs[1, 0, 2]
            + log_probs[0, 1, [1, 3, 4, 5]].logsumexp(0)
            - log_probs[0, 1, [1, 4]].logsumexp(0)
        )
    )
    grad = torch.autograd.grad(expected, z)[0]
    torch.testing.assert_close(grad, v, atol=1e-7, rtol=1e-5)
    torch.testing.assert_close(expected, stats["objective"])
    assert stats["conflict"] == 0.5
    assert not v[~ok].any()
    _, other = logits_loss(z, t, b, ok, (6, 5, 2), loss, f, backward=False, tile=2)
    torch.testing.assert_close(other, stats)


def test_masked_state_nmse_and_no_gradient_in_teacher():
    x = torch.tensor([[[1.0, 2.0]], [[4.0, 6.0]]], requires_grad=True)
    y = torch.tensor([[[2.0, 4.0]], [[1.0, 2.0]]], requires_grad=True)
    z = ratios(x, y, torch.tensor([True, False]))
    assert z.item() == pytest.approx(0.25)
    z.backward()
    assert y.grad is None and not x.grad[1].any() and x.grad[0].any()
    assert ratios(x, y, torch.zeros(2, dtype=torch.bool)) == 0


def test_budgets_and_masks_are_fixed():
    c = config()
    routes = route_plan(c)
    assert routes == route_plan(c)
    assert len(routes) == 8000 and all(len(m) == 1 for m in routes[:1600])
    assert [sum(len(m) == i for m in routes) for i in (1, 2, 3)] == [3520, 3520, 960]
    assert lr_factor(1, c) == 0.0025 and lr_factor(400, c) == 1.0
    assert lr_factor(8000, c) == pytest.approx(0.1)
    assert short_fraction(1, c["loss"]) == 0.1
    assert short_fraction(1600, c["loss"]) == 0.5
    assert short_fraction(8000, c["loss"]) == 0.5


def test_packed_examples_have_independent_offsets_and_answer_only_supervision():
    class Dummy:
        @staticmethod
        def tokens(row):
            return np.asarray(row["ids"])

    r1 = dict(
        n=7, ids=[4, 5, 6, 7, 8, 9, 10], a=[[2, 4], [5, 7]], gold_spans=[[5, 6]], verified=True
    )
    r2 = dict(
        n=6,
        ids=[11, 12, 13, 14, 15, 16],
        a=[[3, 5]],
        verified=True,
        choice={"all": [14, 20], "positive": [14]},
    )
    u = dict(rows=[r2, r1])
    assert denominators(u) == (11, 6, 2)
    batches = list(microbatches(u, config()))
    assert batches == [[r1, r2]]
    blocks = list(collate(Dummy(), batches[0], "cpu", 4))
    assert [x["offset"] for x in blocks] == [0, 2, 4]
    assert [x["valid_n"] for x in blocks] == [4, 4, 3]
    assert [x["choices"] for x in blocks] == [[], [(1, 0, r2["choice"])], []]
    assert torch.cat([b["labels"] for b in blocks], 1).tolist() == [
        [5, 6, 7, 8, 9, 10],
        [12, 13, 14, 15, 16, 0],
    ]
    assert torch.cat([b["answers"] for b in blocks], 1).tolist() == [
        [False, True, True, False, True, True],
        [False, False, True, True, False, False],
    ]
    assert torch.cat([b["gold"] for b in blocks], 1).nonzero().tolist() == [[0, 4]]
