import itertools

import pytest
from occ_distill.models import full_w6 as q
from occ_distill.models.loop_core_int8 import RATIOS
from occ_distill.models.loop_partition import permitted

import torch
from torch.nn import functional as F


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_planes(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    # Sweep every code for the top carrier and every possible partner on each plane.
    a = torch.tensor(
        list(itertools.product(range(-32, 32), repeat=2)), dtype=torch.int8, device=device
    )
    x, y = a.unbind(1)
    raw = torch.stack([x, y, x.flip(0), y], 1)
    for i in range(3):
        part = raw.clone()
        part[:, :3] = part[:, :3].roll(i, 1)
        bank = q.store(part)
        assert bank.shape == (3, 4096, 1)
        assert torch.equal(q.unpack(bank), part)
        # Compare with an independent, ordinary integer 24-bit packing oracle.
        unsigned = part.long() % 64
        word = sum(bank[j].long().flatten() * (256**j) for j in range(3))
        for j in range(3):
            assert torch.equal((word >> (8 * j)) & 63, unsigned[:, j])
        hi = sum(((word >> (8 * j + 6)) & 3) * (4**j) for j in range(3))
        assert torch.equal(hi, unsigned[:, 3])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("size", [(19, 64), (129, 192), (4, 2112)])
def test_fit(size, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    n, k = size
    w = torch.randn(n, k, device=device, dtype=torch.bfloat16)
    w[0].zero_()
    bank, step = q.encode(w)
    ref = q.materialize(bank, step)
    assert torch.equal(ref[0], w[0])
    assert bank.numel() + step.numel() * 2 == w.numel() * 50 // 64
    target = w.float().reshape(-1, 64)
    loss = (ref.float() - w.float()).reshape(-1, 64).square().sum(-1)
    for ratio in RATIOS:
        scale = (target.abs().amax(1, keepdim=True) / 31 * ratio).bfloat16().float()
        code = (target / scale.clamp_min(torch.finfo(torch.float32).tiny)).round().clamp(-31, 31)
        alt = (code * scale).bfloat16().float()
        assert torch.all(loss <= (alt - target).square().sum(-1) + 1.0e-6)
    layer = q.SixBitLinear(bank, step, fused=False)
    assert not list(layer.parameters())
    assert set(layer.state_dict()) == {"bank", "step"}
    assert len(layer.verify(torch.Generator(device=device).manual_seed(7))) == 3
    x = torch.randn((5, 11, k), device=device, dtype=w.dtype)
    assert torch.equal(F.linear(x, ref), layer(x))
    with pytest.raises(ValueError):
        layer.train()(x)
    with pytest.raises(ValueError):
        layer.eval()(x.requires_grad_())


def test_sizes():
    assert q.COUNT == 859832320
    assert 5118523680 - q.SAVED == 4070603040
    assert set(q.SHAPES.values()) == set(q.PLAN)
    for (n, k), names in q.PLAN.items():
        w = q.SixBitLinear(
            torch.empty((3, n, k // 4), device="meta", dtype=torch.uint8),
            torch.empty((n, k // 64), device="meta", dtype=torch.bfloat16),
            fused=True,
        )
        for b, p in zip(q.BATCHES, names, strict=True):
            assert permitted(b, n, k, 64, p) and w.plan[b] == p


def test_reject():
    x = torch.randn(11, 64, dtype=torch.bfloat16)
    for y in (
        x.float(),
        x[:, :33],
        x[:0],
        x.clone().requires_grad_(),
        x * float("inf"),
        x.flatten(),
    ):
        with pytest.raises(ValueError):
            q.encode(y)
    for v in (32, -33):
        with pytest.raises(ValueError):
            q.store(torch.full((3, 4), v, dtype=torch.int8))
    bank, step = q.encode(x)
    for a, b in [
        (bank[:2], step),
        (bank, step[1:]),
        (bank.long(), step),
        (bank, step.float()),
        (bank[:, :, ::2], step),
        (bank, step.clone().requires_grad_()),
    ]:
        with pytest.raises(ValueError):
            q.SixBitLinear(a, b, fused=False)
    with pytest.raises(ValueError):
        q.SixBitLinear(bank, step, fused=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_actual_kernel():
    pytest.importorskip("triton")
    from occ_distill.models.full_w6_kernel import decode, expand
    from occ_distill.models.loop_partition import layouts

    gen = torch.Generator(device="cuda").manual_seed(800)
    n, k = 173, 2112
    raw = torch.randint(-32, 32, (n, k), generator=gen, device="cuda", dtype=torch.int8)
    bank = q.store(raw)
    step = torch.rand(n, k // 64, generator=gen, device="cuda", dtype=torch.bfloat16)
    y = q.materialize(bank, step)
    assert torch.equal(y, expand(bank, step))
    for b in q.BATCHES:
        x = torch.randn(b, 1, k, device="cuda", dtype=torch.bfloat16, generator=gen)
        expected = F.linear(x, y).float()
        for name in layouts(b):
            if permitted(b, n, k, 64, name):
                out = decode(x, bank, step, name).float()
                assert (out - expected).norm() <= 0.003 * expected.norm()
