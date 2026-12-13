"""Direct reconstruction checks independent of the update code."""

import dataclasses

import pytest
from occ_distill.models import visit_tables as t
from occ_distill.models import visit_covariance as c

import torch

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")),
]


def inputs(device="cpu", cols=192):
    rng = torch.Generator().manual_seed(4103)
    a = torch.randn(24, cols, generator=rng).bfloat16()
    b = torch.randn(24, cols, generator=rng).bfloat16()
    b[:, 1::64] = a[:, 1::64]
    u = torch.randn(512, cols, generator=rng)
    features = torch.randn(512, 12, generator=rng)
    u += features @ torch.randn(12, cols, generator=rng)
    u[:, 10] = 0
    a, b, u = [x.to(device) for x in (a, b, u)]
    h = u.T @ u
    seed = t.encode(a, b, h.diagonal())
    return a, b, u, h, seed


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", c.MODES)
def test_preserves_geometry_and_improves_rows(device, mode):
    a, b, u, h, q = inputs(device)
    copies = [v.clone() for v in [q.codes, q.index, q.step, q.centers, h, a, b]]
    p, stats = c.improve(a, b, q, h, mode)
    for old, v in zip(copies, [q.codes, q.index, q.step, q.centers, h, a, b], strict=True):
        assert torch.equal(old, v)
    assert (
        p.bytes() == q.bytes()
        and q.step is p.step
        and q.index is p.index
        and q.centers is p.centers
    )
    assert (p.restore(a)[a == b] == a[a == b]).all()

    # Independently sum output errors in float64 using actual activation samples.
    def losses(packet):
        e = packet.restore(a).double() - b.double()
        energy = u.double().square().sum(0)
        if mode == "full":
            base = (e @ u.double().T).square().sum(1)
        elif mode == "diagonal":
            base = (energy * e.square()).sum(1)
        else:
            base = sum(
                (d @ x.double().T).square().sum(1)
                for d, x in zip(e.split(64, dim=1), u.split(64, dim=1), strict=True)
            )
        return base / energy.mean() + 0.05 * (
            (energy / energy.mean()).clamp_min(1.0e-6) * e.square()
        ).sum(1)

    first, second = losses(q), losses(p)
    assert torch.all(second <= first + 1.0e-4)
    assert stats["before"] == pytest.approx(float(first.sum()), rel=5.0e-6)
    assert stats["after"] == pytest.approx(float(second.sum()), rel=5.0e-6)
    assert stats["rows"] == len(a)
    if mode != "diagonal":
        assert stats["changed"] > 0 and stats["better"] == len(a)
    again, _ = c.improve(a, b, q, h, mode)
    assert torch.equal(p.codes, again.codes)


def test_one_tile_is_full_and_every_grouped_tie_is_exact():
    a, b, _, h, q = inputs(cols=64)
    p, _ = c.improve(a, b, q, h, "block")
    full, _ = c.improve(a, b, q, h, "full")
    assert torch.equal(p.codes, full.codes)
    q = t.encode(a, a, h.diagonal())
    assert q.step.eq(0).all()
    full, stats = c.improve(a, a, q, h, "full")
    assert torch.equal(a, full.restore(a)) and stats["changed"] == 0 and stats["before"] == 0


def test_reject_bad_inputs():
    a, b, u, h, q = inputs()
    neg = h.clone()
    neg[4, 4] = -1
    asym = h.clone()
    asym[1, 2] += 1
    for bad in [h[:3], h[:0, :0], h.double(), h[:3, :3], h * float("nan"), h * 0, neg, asym]:
        with pytest.raises(ValueError):
            c.regularize(bad)
    for args in [
        (a, b, q, h, "other"),
        (a, b.float(), q, h, "block"),
        (a, b, q, h[1:, 1:], "full"),
        (a, b, q, h * float("inf"), "full"),
        (a, b[4:], q, h, "block"),
        (a, b, None, h, "block"),
        (a, b, dataclasses.replace(q, step=-q.step), h, "diagonal"),
    ]:
        with pytest.raises(ValueError):
            c.improve(*args)


def test_cross_group_signal_changes_optimum():
    a, b, _, h, q = inputs()
    blocks = torch.block_diag(*[h[i : i + 64, i : i + 64] for i in range(0, len(h), 64)])
    p, _ = c.improve(a, b, q, h, "block")
    full, _ = c.improve(a, b, q, h, "full")
    control, _ = c.improve(a, b, q, blocks, "full")
    assert torch.equal(p.codes, control.codes) and not torch.equal(p.codes, full.codes)

    def score(packet):
        e = packet.restore(a).double() - b.double()
        return ((e @ c.regularize(h).double()) * e).sum()

    assert score(full) < score(p)
