from types import SimpleNamespace

import pytest
from occ_distill.models.depth_bridge import ResidualMoments, VisitSubstitution

import torch
from torch import nn


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_solve_vs_augmented_lstsq(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("local CUDA not available")
    generator = torch.Generator().manual_seed(249)
    x = torch.randn(500, 11, dtype=torch.float64, generator=generator) + 3
    x[:, 1] = x[:, 0]  # Rank-deficient unregularized design.
    y = (
        x
        + x @ torch.randn(11, 11, dtype=torch.float64, generator=generator) * 0.02
        + torch.arange(11) / 7
    )
    a = ResidualMoments(11, device)
    for i in range(0, len(x), 64):
        a.update(x[i : i + 64].to(device), y[i : i + 64].to(device))
    p, stats = a.fit(dtype=torch.float64)
    loss = torch.eye(11, dtype=x.dtype) * ((x - x.mean(0)).square().sum() / 11 * 0.01).sqrt()
    reg = torch.cat((loss, torch.zeros(11, 1)), 1)
    data = torch.cat((x, torch.ones(500, 1)), 1)
    lhs = torch.cat((data, reg))
    rhs = torch.cat((y - x, torch.zeros_like(loss)))
    ref = torch.linalg.lstsq(lhs, rhs).solution
    assert torch.allclose(p["weight"].cpu(), ref[:-1].T, atol=1e-10)
    assert torch.allclose(p["bias"].cpu(), ref[-1], atol=1e-10)
    assert stats["normalized_residual"] == pytest.approx(
        float((data @ ref - (y - x)).square().sum() / (y - x).square().sum()), abs=1e-10
    )
    p2, z = a.fit()
    assert (
        p2["bias"].dtype == p2["weight"].dtype == torch.bfloat16
        and z["normalized_residual"] < 0.002
    )


def test_reject_bad_calibration():
    a = ResidualMoments(3, "cpu")
    with pytest.raises(ValueError):
        a.update(torch.eye(3), torch.eye(4))
    with pytest.raises(ValueError):
        a.fit()
    a.update(torch.ones(8, 3), torch.ones(8, 3))
    with pytest.raises(ValueError):
        a.fit()
    a.update(torch.full((1, 3), float("nan")), torch.ones(1, 3))
    with pytest.raises(ValueError):
        a.fit()


class Trace(nn.Module):
    schedule = (0, 1, 2)
    input_mix = torch.tensor([0.24, -0.72])

    def _iterate(self, z, depth, cache, valid, scan):
        cache.append((depth, z.clone()))
        return z + depth + 1


@pytest.mark.parametrize("skip", [0, 1, 2])
@pytest.mark.parametrize("correction", [False, True])
def test_visit_identity_and_indices(skip, correction):
    cell = Trace()
    params = {"weight": torch.eye(3), "bias": torch.tensor([3.0, 5.0, 4.0])} if correction else None
    wrapped = VisitSubstitution(cell, skip=skip, coefficients=params)
    hits = []
    x = torch.arange(15).reshape(1, 5, 3).float()
    out = wrapped.loop(x, hits, None, None)
    assert [i for i, _ in hits] == [j for j in range(3) if j != skip]
    z = x
    for j in range(3):
        if j == skip:
            if correction:
                # The residual is rounded before adding it to the identity.
                z = z + (z + params["bias"])
        else:
            if j:
                z = torch.lerp(z, x, cell.input_mix[j - 1].tanh())
            z = z + j + 1
    assert torch.equal(out, z)


def test_collection_and_invalid_visits():
    cell = Trace()
    stats = [ResidualMoments(3, "cpu") for _ in range(3)]
    watch = VisitSubstitution(cell, collect=stats)
    x = torch.arange(15).reshape(1, 5, 3).float()
    hits = []
    y = watch.loop(x, hits, None, None)
    assert torch.equal(y, VisitSubstitution(cell).loop(x, [], None, None))
    for j, a in enumerate(stats):
        before = x if j == 0 else hits[j - 1][1] + j
        assert torch.equal(a.sx, before.double().sum((0, 1))) and a.n == 5
    with pytest.raises(ValueError):
        VisitSubstitution(cell, skip=0, collect=stats)
    with pytest.raises(ValueError):
        VisitSubstitution(SimpleNamespace(schedule=(0, 1)))
    with pytest.raises(ValueError):
        VisitSubstitution(cell, skip=4)
    with pytest.raises(ValueError):
        VisitSubstitution(
            cell, skip=0, coefficients={"bias": torch.zeros(2), "weight": torch.zeros(1, 2)}
        )
