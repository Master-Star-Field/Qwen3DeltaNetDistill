import itertools
from copy import deepcopy

import pytest
from occ_distill.models.loop_delta import LoopLinear
from occ_distill.models.loop_lowbits import sensitivity
from occ_distill.models.shared_corrections import (
    CANDIDATES,
    SharedProjection,
    pack6,
    solve,
    unpack6,
)

import torch
import torch.nn.functional as F
from torch import nn


def source(n=5, k=128, device="cpu"):
    rng = torch.Generator(device=device).manual_seed(60606)
    z = torch.randn(3, n, k, generator=rng, device=device).bfloat16()
    origin = LoopLinear(
        nn.Linear(k, n, bias=False, dtype=torch.bfloat16, device=device), 64, trainable=False
    )
    origin.initialize(z.unbind(0), 1)
    origin.fused = False
    moments = torch.rand(3, k, generator=rng, device=device).square()
    return origin.eval(), moments


def test_all_6bit_pairs_and_lanes():
    values = list(itertools.product(range(-31, 32), repeat=2))
    q = torch.tensor(values, dtype=torch.int8).t().unsqueeze(1)
    q = torch.cat((q, q.flip((0, 2))), -1)
    v = pack6(q)
    assert v.shape == (3, 1, len(values)) and v.dtype == torch.uint8
    for d in (1, 2):
        assert torch.equal(unpack6(v, d), q[d - 1])
    # Decode manually from the physical bytes, independent of lane order.
    for j in (0, 1, len(values) - 1, len(values), len(values) * 2 - 1):
        for d in (0, 1):
            top = int(v[2, 0, j // 2]) // (2 ** (d * 4 + 2 * (j % 2))) % 4
            bottom = int(v[d, 0, j // 2]) // (2 ** (4 * (j % 2))) % 16
            u = top * 16 + bottom
            assert u - 64 * (u >= 32) == int(q[d, 0, j])
    for xx in (q.float(), q[:1], q[:, :, :-1], q.fill_(-32)):
        with pytest.raises(ValueError):
            pack6(xx)
    for d in (0, 3, True, 1.0):
        with pytest.raises(ValueError):
            unpack6(v, d)


@pytest.mark.parametrize("shape", [(2, 64), (129, 192)])
def test_shared_storage_and_elementwise_training_objective(shape):
    src, m = source(*shape)
    a = SharedProjection(src, m, joint=False)
    b = SharedProjection(src, m)
    n, k = shape
    assert not list(b.parameters())
    assert sum(x.numel() * x.element_size() for x in b.buffers()) == n * k * 166 // 64
    assert set(b.state_dict()) == {"anchor", "delta", "steps"}
    assert torch.equal(a.steps, b.steps)
    ref = torch.stack([src.effective(d).float() for d in range(3)])

    def error(model):
        z = torch.stack([model.effective(d).float() for d in range(3)])
        return ((z - ref).square() * sensitivity(m, "joint")[:, None]).sum(0)

    assert torch.all(error(b) <= error(a) + 2e-6)
    assert (error(b) < error(a)).any()
    x = torch.randn(7, k).bfloat16()
    for d in (0, 1, 2):
        y = b.effective(d)
        assert torch.equal(b(x, depth=d), F.linear(x, y))
        if d:
            tie = src.codes[d - 1] == 0
            assert torch.equal(y[tie], b.effective(0)[tie])
    before = [b.effective(i).clone() for i in range(3)]
    b.anchor.zero_()
    assert all(not torch.equal(p, b.effective(d)) for d, p in enumerate(before))


def test_per_coordinate_local_solver_uses_all_three_visits():
    src, m = source(1, 64)
    t = SharedProjection(src, m)
    raw = SharedProjection(src, m, joint=False)
    w = sensitivity(m, "joint")
    target = torch.stack([src.effective(d).float()[0] for d in range(3)])
    chosen = torch.stack([t.effective(d).float()[0] for d in range(3)])
    val = ((chosen - target).square() * w).sum(0)
    for j in range(64):
        losses = []
        for shift in CANDIDATES:
            q = max(-127, min(127, int(raw.anchor[0, j]) + shift))
            z = t.steps[:, 0, 0].float()
            y = q * z[0]
            updates = ((target[1:, j] - y) / z[1:]).round().clamp(-31, 31)
            updates[src.codes[:, 0, j] == 0] = 0
            approx = torch.cat((y[None], y + updates * z[1:])).bfloat16().float()
            losses.append(((approx - target[:, j]).square() * w[:, j]).sum().item())
        assert val[j].item() == pytest.approx(min(losses), abs=2e-6)


def test_ties_zero_blocks_and_checks():
    src, m = source()
    with pytest.raises(ValueError):
        SharedProjection(deepcopy(src).train(), m)
    with pytest.raises(ValueError):
        SharedProjection(src, m * 0)
    with pytest.raises(ValueError):
        solve(src.weight, src.codes, src.scales, m * float("nan"))
    with pytest.raises(ValueError):
        solve(src.weight.float(), src.codes, src.scales, m)
    src.weight.zero_()
    src.codes.zero_()
    src.scales.zero_()
    t = SharedProjection(src, m)
    assert all(not t.effective(d).any() for d in range(3))
    with pytest.raises(ValueError):
        t.effective(False)
    with pytest.raises(ValueError):
        t.train()(torch.zeros(3, 128).bfloat16(), depth=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_storage_reference_cuda():
    src, m = source(257, 512, "cuda")
    v = SharedProjection(src, m)
    y = torch.randn(32, 1, 512, device="cuda", dtype=torch.bfloat16)
    for i in range(3):
        assert v(y, depth=i).equal(F.linear(y, v.effective(i)))
    p = pack6(torch.randint(-31, 32, (2, 11, 512), dtype=torch.int8, device="cuda"))
    assert p.cpu().equal(pack6(torch.stack([unpack6(p, d).cpu() for d in (1, 2)])))
