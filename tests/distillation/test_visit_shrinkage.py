import pytest
from occ_distill.models import visit_shrinkage as s

import torch


def test_known_trace_and_no_false_correlations():
    assert s.estimate(4, 17, 8) == pytest.approx(20 / (17.5 * 4))
    assert s.estimate(4, 17, 4) == 1.0
    assert s.estimate(1, 1, 1) == 1.0
    g = torch.diag(torch.arange(1024, dtype=torch.float32))
    y, meta = s.shrink(g, 1000)
    assert meta["alpha"] == 1.0 and meta["channels"] == 1023
    assert torch.equal(g, y) and g.data_ptr() != y.data_ptr()


@pytest.mark.parametrize("scale", [1.0e-5, 1.0, 1.0e4])
def test_formula23_with_independent_double_reference(scale):
    g = torch.Generator().manual_seed(49721)
    a = torch.randn(89, 9, generator=g) @ torch.randn(9, 112, generator=g)
    a[:, 3] = 0
    x = a * torch.linspace(0.5, 50.0, 112) * scale
    h = x.T @ x
    older = h.clone()
    y, v = s.shrink(h, len(x))
    z = x.double()[:, h.diagonal() > 0]
    z = z / z.norm(dim=0)
    corr = z.T @ z
    p = len(corr)
    tr = corr.trace()
    t2 = (corr @ corr).trace()
    ref = min(1.0, float(((1 - 2 / p) * t2 + tr**2) / ((len(x) + 1 - 2 / p) * (t2 - tr**2 / p))))
    assert v["alpha"] == pytest.approx(ref, rel=1.0e-5)
    assert torch.equal(h, older) and torch.equal(y.diagonal(), h.diagonal())
    assert torch.allclose(y, (1 - ref) * h + ref * h.diagonal().diag(), rtol=1.0e-5)
    assert torch.equal(y[3], torch.zeros_like(y[3]))


def test_negative_cases():
    h = torch.eye(16)
    z = h.clone()
    z[1, 2] = 0.1
    w = h.clone()
    w[3, 4] = w[4, 3] = 2.0
    for q in (h[:3], h[:0, :0], h.double(), h * float("inf"), -h, h * 0, z, w):
        with pytest.raises(ValueError):
            s.shrink(q, 512)
    for n in (0, -1, None, True):
        with pytest.raises(ValueError):
            s.shrink(h, n)
    for norm in (3.0, -4.0, 17.0, float("nan")):
        with pytest.raises(ValueError):
            s.estimate(4, 32, norm)


@pytest.mark.parametrize("energy", [1.0e-10, 1.0, 1.0e10])
def test_symmetry_uses_channel_energy_even_at_near_zero_correlation(energy):
    h = torch.eye(3) * energy
    h[0, 1] = energy * 1.0e-7
    s.shrink(h, 64)
    h[0, 1] = energy * 0.1
    with pytest.raises(ValueError, match="asymmetric"):
        s.shrink(h, 64)
