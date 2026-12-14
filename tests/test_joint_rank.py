import math
from pathlib import Path

import pytest
import torch

from occ_distill.training import joint_rank as j


def test_full_episodes_and_schedule():
    cfg = j.base.read(Path("configs/distillation/joint_rank.json"))
    j.validate(cfg)
    assert j.SCHEDULE["epochs"] * j.SCHEDULE["tokens"] == 2051544
    assert j.scale(1) < j.scale(12) > j.scale(256)
    assert j.scale(257) < j.scale(268) > j.scale(768) > 0
    assert j.scale(268) == 0.30
    assert all(0 < j.scale(i) <= 1 and math.isfinite(j.scale(i)) for i in range(1, 769))
    with pytest.raises(ValueError):
        j.scale(0)
    cfg["joint"]["rank"] += 1
    with pytest.raises(ValueError):
        j.validate(cfg)


def test_tied_optimizer_uses_one_parameter():
    dims = (12, 8)
    mats = j.basis.factorize([torch.randn(dims) for _ in range(4)], "pair", 3, 11)
    model = torch.nn.ModuleList(mats)
    cores, parts = j.rank.split_parameters(model)
    assert not cores and len(parts) == 6
    assert sum(p.numel() for p in parts) == 3 * (12 + 8) + 4 * 9
