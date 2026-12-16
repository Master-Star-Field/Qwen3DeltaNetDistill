from copy import deepcopy

import pytest
from occ_distill.data.condition_pairs import ICONS, PEOPLE, encode, render, verify, candidates
from occ_distill.training.condition_loss import signal, readout, objective, selective_penalty

import torch


@pytest.mark.parametrize("split", ["train", "validation"])
def test_verify(split):
    rows = candidates(split, 128, 16193)
    assert rows == candidates(split, 128, 16193) and len(verify(rows, split, 128)) == 128
    assert len({q for r in rows for q in r["views"]}) == 512
    assert not set(PEOPLE["train"]) & set(PEOPLE["validation"])
    assert not set(ICONS["train"]) & set(ICONS["validation"])
    for problem in ("wrong", "repeated", "swapped"):
        bad = deepcopy(rows)
        if problem == "wrong":
            bad[0]["answers"].reverse()
        if problem == "repeated":
            bad[0] = bad[1]
        if problem == "swapped":
            bad[0]["split"] = "other"
        with pytest.raises(ValueError):
            verify(bad, split, 128)


def test_separated_reference():
    with pytest.raises(ValueError):
        render("train", "compare", PEOPLE["train"][:4], ICONS["train"][:4], [0, 1], 1)
    with pytest.raises(ValueError):
        render("train", "relay", PEOPLE["train"][:4], ICONS["train"][:4], [1, 3], 3)


def test_encode_rejects_split_targets():
    from types import SimpleNamespace

    tok = SimpleNamespace(encode=lambda x, **kw: SimpleNamespace(ids=list(x)))
    with pytest.raises(ValueError, match="single-token"):
        encode(candidates("train", 8, 3), tok)


def test_discriminates_rewrites():
    t = torch.tensor(
        [
            [3.0, 3.0, -3.0, -3.0],
            [9.0, -3.0, -9.0, 3.0],
            [3.0, 3.0, 3.0, 3.0],
            [-4.0, -4.0, 4.0, 4.0],
        ]
    )
    s = torch.zeros_like(t, requires_grad=True)
    p, w = selective_penalty(s, t)
    assert w.tolist() == [1, 0, 0, 0] and p > 0
    p.backward()
    assert torch.all(s.grad[1:] == 0)
    assert torch.all(s.grad[0, :2] < 0) and torch.all(s.grad[0, 2:] > 0)
    assert torch.isclose(s.grad[0].sum(), torch.tensor(0.0))
    assert selective_penalty(s + 23, t - 55)[0] == p
    assert selective_penalty(s, t[:, [1, 0, 3, 2]])[0] == p
    assert selective_penalty(t + 1, t)[0] == 0
    assert selective_penalty(t * 9, t)[0] == 0


def test_controls_have_same_kl_and_ce():
    a = torch.tensor(
        [[[4.0, 1.0, 0.0], [4.0, 1.0, 0.0], [1.0, 4.0, 0.0], [1.0, 4.0, 0.0]]], requires_grad=True
    )
    b = torch.zeros_like(a, requires_grad=True)
    ids = torch.tensor([[0, 1]])
    x, m = objective(b, a, ids, scale=0.0)
    y, k = objective(b, a, ids, scale=0.5)
    assert all(torch.equal(m[j], k[j]) for j in ("kl", "ce", "penalty", "gate"))
    assert y > x > 0
    assert torch.isclose(y - x, 0.5 * k["penalty"])
    assert torch.isclose(x, 0.5 * (m["ce"] + m["kl"]))
    y.backward()
    assert a.grad is None and torch.isfinite(b.grad).all()
    assert b.grad[0, 0, 0] < 0 and b.grad[0, 3, 1] < 0
    assert objective(a, a, ids, scale=0.5)[1]["kl"].abs() < 1e-6
    assert readout(a, ids)["whole"] == readout(a, ids)["both"] == 1
    assert readout(b, ids)["whole"] == readout(b, ids)["both"] == 0
    assert readout(b, ids)["same"] == 1
    assert readout(b, ids)["accuracy"] == 0.5
    with pytest.raises(ValueError):
        objective(a, a, ids, scale=2)
    with pytest.raises(ValueError):
        objective(a, a, ids * 0, scale=0.5)
    with pytest.raises(ValueError):
        signal(torch.ones(7, 3))


def test_forced_pair_is_not_full_vocabulary():
    logits = torch.tensor(
        [[[4.0, 1.0, 99.0], [4.0, 1.0, 99.0], [1.0, 4.0, 99.0], [1.0, 4.0, 99.0]]]
    )
    x = readout(logits, torch.tensor([[0, 1]]))
    assert x["accuracy"] == 0 and x["ranking"] == 1 and x["both"] == 1
    assert x["probability"] < 1.0e-10 and x["nll"] > 90
