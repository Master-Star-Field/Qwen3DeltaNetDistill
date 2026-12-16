import pytest
import torch

from occ_distill.models import fixed_storage as f
from occ_distill.models import shared_ffn as sf


@pytest.mark.parametrize("kind", sf.RANKS)
def test_equations_and_sharing(kind):
    torch.manual_seed(8)
    stats = sf.LossStats()
    u = torch.randn(16, 3)
    v = torch.randn(16, 3)
    sample = torch.randn(256, 16)
    target = {}
    for i in sf.SLOTS:
        target[i] = sample @ u @ torch.randn(3, 3) @ v.T
        stats.add(i, sample, target[i])
    bank = sf.fit(stats, kind, 3, 0.00001)
    assert len(bank) == 24
    for i in sf.SLOTS:
        got = bank[str(i)](sample.bfloat16()).float()
        assert (got - target[i]).norm() / target[i].norm() < 0.02
    if kind in ("output", "pairs", "tucker"):
        assert bank["0"].u is bank["1"].u
        assert (bank["0"].u is bank["8"].u) == (kind != "pairs")
    if kind in ("input", "pairs", "tucker"):
        assert bank["0"].v is bank["1"].v
    if kind == "private":
        assert bank["0"].v is not bank["1"].v


def test_recovery_allocations():
    local = sf.size("private", 64)
    for k, r in sf.RANKS.items():
        assert abs(sf.size(k, r) / local - 1) < 0.04
        assert f.expected_bytes(128, sf.size(k, r)) <= f.LIMIT
    with pytest.raises(ValueError):
        sf.size("unknown", 128)
