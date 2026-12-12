"""Verify the scratch arena never changes a cache entry, live history, or attention result."""

import pytest
from occ_distill.evaluation.kv_layout import grouped
from occ_distill.evaluation.kv_prefix import Prefix, PrefixArena

import torch


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    return request.param


def draw(shape, generator):
    return torch.randn(*shape, generator=generator, device=generator.device, dtype=torch.bfloat16)


@pytest.mark.parametrize("prompt", [63, 64, 127, 128, 129, 256, 387, 584])
@torch.inference_mode()
def test_repeated_full_and_partial_tiles(device, prompt):
    gen = torch.Generator(device=device).manual_seed(606)
    b, h, d, t = 2, 2, 64, 128
    left = torch.tensor([0, prompt // 3], device=device)

    def create():
        return Prefix(b, h, prompt + 9, d, prompt, t, device)

    layers = [(create(), create()) for _ in range(3)]
    arena = PrefixArena()
    for _ in range(2):
        addresses = set()
        for a, z in layers:
            a.reset()
            z.reset()
        for start in range(0, prompt, t):
            end = min(prompt, start + t)
            col = torch.arange(end, device=device)
            mask = (col[None, None, None, :] >= left[:, None, None, None]) & (
                col[None, None, None, :] <= col[start:end][None, None, :, None]
            )
            for a, z in layers:
                q = draw((b, h * 2, end - start, d), gen)
                k, v = [draw((b, end - start, h, d), gen).transpose(1, 2) for _ in range(2)]
                x = a.prefill(k, v, start, left)
                y = z.prefill(k, v, start, left, arena=arena)
                for u, w in zip(x, y, strict=True):
                    assert u.stride() == w.stride() and torch.equal(u, w)
                if start:
                    addresses.add(tuple(r.data_ptr() for r in y))
                    assert y[0].data_ptr() != y[1].data_ptr()
                    assert all(r.is_contiguous() for r in y)
                if end == prompt or start == 0:
                    assert torch.equal(grouped(q, *x, mask), grouped(q, *y, mask))
        if prompt <= t:
            assert not addresses and arena.live == 0
        else:
            assert len(addresses) == 1 and arena.live == b * h * prompt * d * 4
        arena.release()
        assert arena.live == 0
        for a, z in layers:
            assert a.bytes(a.capacity) == z.bytes(z.capacity)
            assert all(
                torch.equal(getattr(z.packed, name), item) for name, item in vars(a.packed).items()
            )
            for j in range(prompt, prompt + 9):
                k, v = [draw((b, h, 1, d), gen) for _ in range(2)]
                pos = torch.tensor([j], device=device)
                x = a.append(k, v, pos)
                y = z.append(k, v, pos)
                for u, w in zip(x, y, strict=True):
                    assert torch.equal(u, w)
            assert arena.live == 0


def test_reject_changed_geometry_and_alias(device):
    g = torch.Generator(device=device).manual_seed(44)
    q = draw((1, 2, 128, 64), g)
    arena = PrefixArena()
    for args in (
        (q, q, 255, 256),
        (q, q[:, 1:], 256, 256),
        (q, q.float(), 256, 256),
        (q, q, 256, 0),
        (q, q, 256, 128),
        (q, q, 256.0, 256),
    ):
        with pytest.raises(ValueError):
            arena.history(*args)
        assert not arena.live
    k, v = arena.history(q, q, 512, 256)
    with pytest.raises(ValueError):
        arena.history(q, q, 256, 256)
    with pytest.raises(ValueError):
        arena.history(k, v, 512, 384)
    if device == "cuda":
        with torch.cuda.stream(torch.cuda.Stream()):
            with pytest.raises(ValueError):
                arena.history(q, q, 512, 256)
    arena.release()
    arena.history(q, q, 256, 256)
    assert arena.live == 4 * q.numel() * 2
    arena.release()
