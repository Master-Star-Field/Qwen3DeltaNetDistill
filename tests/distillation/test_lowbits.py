"""Cross-check packed export against an independent scalar solver."""

import itertools

import pytest
from occ_distill.models.loop_delta import LoopLinear
from occ_distill.models.loop_lowbits import (
    RATIOS,
    ResidueProjection,
    unpack,
    fit_visits,
    sensitivity,
)

import torch


def layer(n=3, k=128, device="cpu"):
    torch.manual_seed(249)
    m = LoopLinear(
        torch.nn.Linear(k, n, device=device, bias=False, dtype=torch.bfloat16),
        64,
        trainable=False,
    )
    m.initialize(torch.randn(3, n, k, device=device).bfloat16().unbind(), 1)
    m.fused = False
    return m.eval()


@pytest.mark.parametrize("common", [1, 4])
def test_decode_all_words(common):
    values = torch.arange(-32768, 32768, dtype=torch.int32)
    private = (16 - common) // 3
    stride = 1 << common
    rest = values.remainder(65536)
    low = rest.remainder(stride)
    rest = rest // stride
    for d in range(3):
        q = rest.remainder(1 << private) - (1 << (private - 1))
        rest = rest // (1 << private)
        assert torch.equal(unpack(values.short(), d, common=common), q * stride + low)
    assert not rest.any()


def bf(x):
    return torch.tensor(x).bfloat16().item()


@pytest.mark.parametrize("common", [1, 4])
def test_scale_and_residue_against_scalar(common):
    m = layer(1, 64)
    moments = torch.rand(3, 64)
    weights = sensitivity(moments, "joint")
    candidate = ResidueProjection(m, moments, common=common)
    target = [m.effective(d)[0].float().tolist() for d in range(3)]
    weights = weights.tolist()
    stride = 1 << common
    center = 1 << ((16 - common) // 3 - 1)
    radius = max(map(abs, itertools.chain(*target))) / (stride * center - 1)

    def score(step):
        def error(i, r):
            total = 0.0
            for d in range(3):
                w = target[d][i]
                q = min(center - 1, max(-center, round((w / step - r) / stride)))
                total += weights[d][i] * (w - bf((q * stride + r) * step)) ** 2
            return total

        return sum(min(error(i, r) for r in range(stride)) for i in range(64))

    best = min(score(bf(radius * r)) for r in RATIOS)
    true = torch.stack([m.effective(d) for d in range(3)])[:, 0].float()
    result = torch.stack([candidate.effective(d) for d in range(3)])[:, 0].float()
    assert ((result - true).square() * torch.tensor(weights)).sum().item() == pytest.approx(
        best, rel=2e-6
    )


@pytest.mark.parametrize("common", [1, 4])
def test_storage_zero_rows_ties_and_all_visits(common):
    m = layer(131, 128)
    m.weight[5].zero_()
    m.scales[:, 5].zero_()
    m.codes[:, 5].zero_()
    m.weight[:, 0] = 0
    m.codes[:, :, 0] = 0
    small = ResidueProjection(m, torch.rand(3, 128), common=common)
    assert len(list(small.parameters())) == 0
    assert set(small.state_dict()) == {"word", "step"}
    assert sum(t.nbytes for t in small.buffers()) == m.weight.numel() * 130 // 64
    tied = (m.codes == 0).all(0)
    x = torch.randn(4, 17, 128).bfloat16()
    for d in range(3):
        eff = small.effective(d)
        assert eff.dtype == torch.bfloat16
        assert torch.equal(eff[tied], small.effective(0)[tied])
        assert not eff[5].any()
        assert torch.equal(small(x, depth=d), torch.nn.functional.linear(x, eff))


def test_validation_and_input_guard():
    m = layer()
    moments = torch.rand(3, 128)
    assert torch.allclose(sensitivity(moments, "joint").mean(1), torch.ones(3))
    assert torch.equal(sensitivity(moments, "first")[2], sensitivity(moments, "joint")[0])
    for bad in (moments * float("nan"), -moments, moments[:2], moments[:, :64], moments * 0):
        with pytest.raises(ValueError):
            ResidueProjection(m, bad)
    for common in [True, 2, 3]:
        with pytest.raises(ValueError):
            ResidueProjection(m, moments, common=common)
    q = ResidueProjection(m, moments)
    with pytest.raises(ValueError):
        q.effective(True)
    with pytest.raises(ValueError):
        q.install({1: "native"})
    with pytest.raises(ValueError):
        q.train()(torch.randn(1, 128).bfloat16(), depth=1)
    with pytest.raises(ValueError):
        ResidueProjection(m.train(), moments)
    m.eval().codes.fill_(1)
    with pytest.raises(ValueError):
        ResidueProjection(m, moments)
    with pytest.raises(ValueError):
        fit_visits(m.weight.float(), m.codes, m.scales, moments)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_cuda_joint_fit():
    m = layer(4, 256, device="cuda")
    moments = torch.rand(3, 256, device="cuda")
    reference = ResidueProjection(m, moments, search=False)
    optimized = ResidueProjection(m, moments)
    w = sensitivity(moments, "joint")

    def score(o):
        return sum(
            ((m.effective(d).float() - o.effective(d).float()).square() * w[d]).sum()
            for d in range(3)
        )

    assert score(optimized) <= score(reference)
