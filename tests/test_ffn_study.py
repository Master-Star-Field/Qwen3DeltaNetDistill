from pathlib import Path

import pytest
import torch

from occ_distill.training import ffn_study as f


def test_roster():
    assert f.base.read(Path("configs/distillation/ffn_study.json"))["ffn_study"] == f.PLAN
    assert len({r[0] for r in f.roster()}) == 28


@pytest.mark.parametrize("kind", f.METHODS)
def test_equal_cost_and_energy(kind):
    x = torch.arange(1, 21).float()
    w = x.flip(0)
    mask = f.select(x, w, kind, 3, 111)
    assert (mask == 0).sum() == 3
    assert torch.equal(f.select(x, w, kind, 3, 111), mask)
    with pytest.raises(ValueError):
        f.select(x, w, kind, 20, 99)
    if kind == "gain":
        torch.testing.assert_close((x * w * mask.square()).sum(), (x * w).sum())
    elif kind == "weight":
        assert (mask[-3:] == 0).all()
    elif kind == "act":
        assert (mask[:3] == 0).all()
