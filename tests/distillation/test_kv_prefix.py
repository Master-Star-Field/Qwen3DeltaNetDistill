from itertools import chain

import pytest
from occ_distill.evaluation.kv_prefix import Prefix, pack, plan

import torch


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return request.param


def sample(shape, device, seed=852):
    gen = torch.Generator(device=device).manual_seed(seed)
    return tuple(
        torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen) for _ in range(2)
    )


def test_axes_and_empty_groups(device):
    k, v = sample((2, 2, 128, 256), device)
    k[:, :, :64, 72] = 0
    v[:, :, 76, :64] = 0
    p = pack(k, v)
    u, w = p.decode(0, 128)
    assert p.bytes() == sum(x.numel() * x.element_size() for x in vars(p).values())
    assert p.bytes() == 2 * k.numel() * 33 // 32
    assert u[:, :, :64, 72].count_nonzero() == 0
    assert w[:, :, 76, :64].count_nonzero() == 0
    assert torch.isfinite(u).all() and torch.isfinite(w).all()
    for x, y in [(u, k), (w, v)]:
        assert (x.float() - y.float()).norm() / y.float().norm() < 0.009
    assert torch.equal(
        (k[:, :, :64, 86].float().abs().amax(-1) / 127).bfloat16(), p.key_step[:, :, 0, 86]
    )
    assert torch.equal(
        (v[:, :, 70, :64].float().abs().amax(-1) / 127).bfloat16(), p.value_step[:, :, 70, 0]
    )
    with pytest.raises(ValueError):
        p.decode(25, 75)


@pytest.mark.parametrize("prompt", [1, 63, 64, 127, 128, 193, 256, 387])
def test_dynamic_tail_and_causality(device, prompt):
    c = Prefix(2, 2, prompt + 9, 128, prompt, 128, device)
    left = torch.tensor([0, prompt // 3], device=device)
    k, v = sample((2, 2, prompt + 9, 128), device)
    for begin in range(0, prompt, 128):
        end = min(prompt, begin + 128)
        u, w = c.prefill(k[:, :, begin:end], v[:, :, begin:end], begin, left)
        for live, real in zip((u, w), (k, v), strict=True):
            assert torch.equal(live[:, :, begin:], real[:, :, begin:end])
            if begin:
                assert torch.count_nonzero(live[1, :, : min(begin, prompt // 3)]) == 0
                assert (live[0, :, :begin].float() - real[0, :, :begin].float()).norm() / real[
                    0, :, :begin
                ].float().norm() < 0.009
    for j in range(prompt, prompt + 9):
        c.append(k[:, :, j : j + 1], v[:, :, j : j + 1], torch.tensor([j], device=device))
    assert c.bytes(c.capacity) == sum(
        x.numel() * x.element_size() for x in chain(c.tail, vars(c.packed).values())
    )
    assert c.bytes(c.prompt) == c.bytes(c.capacity) - 2 * 2 * 128 * 9 * 4
    for live, real in zip(c.tail, (k, v), strict=True):
        assert torch.equal(live, real[:, :, c.end :])
    c.reset()
    with pytest.raises(ValueError):
        c.append(k[:, :, :1], v[:, :, :1], torch.tensor([0], device=device))


def test_never_use_future_scale_in_current_tile(device):
    c = Prefix(1, 1, 160, 64, 128, 128, device)
    left = torch.tensor([0], device=device)
    k, v = sample((1, 1, 128, 64), device)
    a, b = c.prefill(k, v, 0, left)
    old = c.packed.key_step.clone()
    c.reset()
    altered = k.clone()
    altered[:, :, 18:, :] = 1e4
    x, y = c.prefill(altered, v, 0, left)
    assert not torch.equal(old, c.packed.key_step)
    assert torch.equal(x[:, :, :18], a[:, :, :18])
    assert torch.equal(y, b)


def test_padding_does_not_change_quantization_scale(device):
    c = Prefix(1, 1, 160, 64, 128, 128, device)
    left = torch.tensor([29], device=device)
    k, v = sample((1, 1, 128, 64), device)
    c.prefill(k, v, 0, left)
    old = {key: x.clone() for key, x in vars(c.packed).items()}
    k[:, :, :29] = 3e5
    v[:, :, :29] = 1.0e3
    c.reset()
    c.prefill(k, v, 0, left)
    for key, x in vars(c.packed).items():
        assert torch.equal(old[key], x)


def test_illegal_shapes():
    for args in [(25, 26, 10), (25, 22, 64), (0, 128, 64)]:
        with pytest.raises(ValueError):
            plan(*args)
    with pytest.raises(ValueError):
        pack(*sample((1, 1, 64, 65), "cpu"))
    c = Prefix(2, 1, 160, 64, 155, 128, "cpu")
    with pytest.raises(ValueError):
        c.prefill(*sample((2, 1, 75, 64), "cpu"), 0, torch.tensor([0, 5]))
    with pytest.raises(ValueError):
        c.bytes(80)


def test_concrete_large_budget_on_meta():
    p = Prefix(32, 4, 33024, 256, 32768, 2048, "meta")
    assert p.bytes(33024) * 8 / 2**30 == 16.75
    assert (32 * 4 * 33024 * 256 * 4 * 8 - p.bytes(33024) * 8) / 2**30 == 15.5
