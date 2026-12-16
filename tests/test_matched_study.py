from pathlib import Path

import pytest
import torch

from occ_distill.training import matched_study as exp

mb = exp.mb


def test_all_105_partitions_no_duplicate_ids():
    plans = list(mb.partitions(list(range(8))))
    assert len(plans) == len(set(plans)) == 105
    assert all(sorted(k for pair in p for k in pair) == list(range(8)) for p in plans)
    assert (
        exp.PLAN
        == exp.study.base.read(Path("configs/distillation/matched_study.json"))["matched_study"]
    )


def test_angular_matching_invariant_under_rotation():
    u = torch.eye(16)
    bases = [u[:, 2 * (i % 4) : 2 * (i % 4) + 2] for i in range(8)]
    bases[5] = bases[5].flip(1)
    mat = mb.affinity([(a, a) for a in bases])
    found = mb.pairings(mat, 421)
    assert found["best"]["pairs"] == ((0, 4), (1, 5), (2, 6), (3, 7))
    assert found["best"]["similarity"] == 1
    assert found["worst"]["similarity"] == 0
    assert found["adjacent"]["pairs"] == ((0, 1), (2, 3), (4, 5), (6, 7))
    with pytest.raises(ValueError):
        mb.pairings(mat[:5], 13)


def test_same_cost_and_analytic_output():
    torch.manual_seed(8)
    stats = mb.sf.LossStats()
    xx = torch.randn(99, 16)
    for i in mb.sf.SLOTS:
        stats.add(i, xx, torch.randn_like(xx))
    data, similarity = mb.geometry(stats, 5, 0.1)
    assert torch.allclose(similarity, similarity.T)
    for record in mb.pairings(similarity, 94).values():
        banks = [mb.fit(stats, data, record["pairs"], 8, 0.1, conditioned=v) for v in (False, True)]
        errors = []
        for bank in banks:
            assert sum(p.numel() for p in bank.parameters()) == 4 * 2 * 16 * 8 + 24 * 8**2
            errors.append(
                sum(
                    (xx @ bank[str(i)].dense().float().T).square().sum()
                    - 2 * (stats.xy[i] * bank[str(i)].dense().float().T).sum()
                    for i in mb.sf.SLOTS
                )
            )
        assert errors[1] < errors[0]
