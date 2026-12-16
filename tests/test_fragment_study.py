from pathlib import Path

import pytest
import torch

from occ_distill.training import fragment_study as exp

fr = exp.fragments


def test_protocol():
    assert (
        exp.PLAN
        == exp.study.base.read(Path("configs/distillation/fragment_study.json"))["fragment_study"]
    )


def test_signed_coefficients_recover_scaled_directions():
    atoms = torch.eye(16)
    x = torch.zeros(11, 16)
    x[:, 1] = -3
    x[:, 14] = 8
    idx, coef = fr.closest(x, atoms, 2)
    torch.testing.assert_close((atoms[idx] * coef[:, :, None]).sum(1), x, atol=0.001, rtol=0.0002)
    with pytest.raises(ValueError):
        fr.closest(x, atoms, 32)


def test_one_bank_and_payload_deduplication():
    torch.manual_seed(110)
    samples = [torch.randn(64, 8) for _ in range(6)]
    model = fr.Codebook(samples, 16, 128, 2, 114, 4)
    restored = [model.decode(i) for i in range(len(samples))]
    assert all(x.shape == (64, 8) for x in restored)
    assert model.indices.dtype == torch.int16
    assert model.bytes() == 128 * 16 * 2 + 64 * 8 * 6 // 16 * 2 * 4
    model.requires_grad_(True)
    loss = sum(model.decode(i).float().square().sum() for i in range(6))
    loss.backward()
    assert model.bank.grad.abs().max() > 0
    assert model.factors.grad.abs().max() > 0


def test_deterministic_cpu_and_zero_directions():
    x = torch.randn(128, 8)
    x[0] = 0
    a = fr.spherical(x, 32, 55, 4)
    b = fr.spherical(x, 32, 55, 4)
    assert torch.isfinite(a).all() and torch.equal(a, b)
    ids, coef = fr.closest(x, a, 2)
    assert not coef[0].any()
    assert ids.max() < 32
