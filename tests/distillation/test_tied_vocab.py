from copy import deepcopy

import pytest
from occ_distill.models.tied_vocab import (
    CHUNK,
    SHAPE,
    SAVING,
    FrozenVocabulary,
    fit,
    unpack,
    tied_scores,
)

import torch
import torch.nn.functional as F
from torch import nn


def table(rows=37, k=192):
    rng = torch.Generator().manual_seed(41004)
    w = torch.randn(rows, k, generator=rng).mul(0.014).bfloat16()
    w[0].zero_()
    w[1, 0] = 3.0
    return nn.Embedding.from_pretrained(w, freeze=True, padding_idx=0).eval()


@pytest.mark.parametrize("size", [19, CHUNK + 7])
def test_one_table_two_paths(size):
    src = table(size)
    before = src.weight.clone()
    t = FrozenVocabulary(src)
    assert src.weight.equal(before)
    assert not list(t.parameters()) and set(t.state_dict()) == {"bank", "step"}
    assert sum(x.numel() * x.element_size() for x in t.buffers()) == size * 192 * 66 // 64
    exact = unpack(t.bank, t.step)
    for ids in [
        torch.tensor([[0, 1, size - 1], [4, 4, 0]]),
        torch.arange(size, dtype=torch.int32)[::2],
        torch.tensor(7),
        torch.tensor([], dtype=torch.long),
    ]:
        assert t(ids).equal(F.embedding(ids, exact))
    assert t(torch.tensor(0)).count_nonzero() == 0
    x = t(torch.arange(18)).reshape(3, 6, 192).transpose(0, 1)
    assert tied_scores(t, x).equal(F.linear(x, exact))
    assert tied_scores(src, x).equal(F.linear(x, src.weight))
    assert tied_scores(t, x).shape == (6, 3, size)
    # A change in one stored row affects both lookup and unnormalized full scores.
    assert tied_scores(t, x)[..., 1].count_nonzero() > 0
    t.bank[1].zero_()
    assert t(torch.tensor(1)).count_nonzero() == 0
    assert tied_scores(t, x)[..., 1].count_nonzero() == 0
    assert SHAPE == (248320, 2560) and SAVING == 615833600


def test_monotonic_search_and_signs():
    w = table().weight
    a, b = fit(w)
    z = unpack(*fit(w, search=False))

    def sq(q):
        return (w.float() - q.float()).square().reshape(-1, 64).sum(1)

    assert (sq(unpack(a, b)) <= sq(z) + 1e-8).all()
    assert a.min() >= -127 and a.max() <= 127 and b.min() >= 0 and a.dtype == torch.int8
    assert (a[0] == 0).all() and (b[0] == 0).all()
    assert torch.equal(a, -fit(-w)[0])
    assert torch.equal(b, fit(-w)[1])


def test_reject_unsafe_table_and_inputs():
    src = table()
    with pytest.raises(ValueError):
        FrozenVocabulary(deepcopy(src).train())
    with pytest.raises(ValueError):
        FrozenVocabulary(deepcopy(src).requires_grad_(True))
    with pytest.raises(ValueError):
        FrozenVocabulary(table(11, 63))
    with pytest.raises(ValueError):
        FrozenVocabulary(src.float())
    src = table()
    t = FrozenVocabulary(src)
    src.weight[1, 0] = torch.inf
    with pytest.raises(ValueError):
        FrozenVocabulary(src)
    with pytest.raises(ValueError):
        t(torch.tensor([0.0]))
    with pytest.raises(ValueError):
        t.project(torch.zeros(1, 192))
    with pytest.raises(ValueError):
        t.project(torch.zeros(2, 191, dtype=torch.bfloat16))
    with pytest.raises(IndexError):
        t(torch.tensor([-1]))
    with pytest.raises(IndexError):
        t(torch.tensor([37]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_reference_gpu_lookup_and_full_head():
    src = table(1027, 256).cuda()
    t = FrozenVocabulary(src)
    ids = torch.arange(97, device="cuda").view(1, 97)
    reg = unpack(t.bank, t.step)
    assert torch.equal(t(ids), reg[ids])
    for m in (1, 8, 11, 16, 19, 32, 63, 64):
        x = t(ids[0, :m])
        assert t.project(x).equal(F.linear(x, reg))
    assert len(list(t.buffers())) == 2
