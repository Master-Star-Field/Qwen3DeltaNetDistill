import pytest
from occ_distill.evaluation import prefill_views
from occ_distill.evaluation.kv_layout import grouped

import torch


def draw(h, r, n, t, d, device, dtype):
    g = torch.Generator(device=device).manual_seed(h * 419 + r * 107 + t)

    def x(count, seq):
        return torch.randn(1, seq + 3, count, d, device=device, dtype=dtype, generator=g)[
            :, 1 : seq + 1
        ].transpose(1, 2)

    q = x(h * r, t)
    k, v = [x(h, n) for _ in range(2)]
    mask = torch.arange(n, device=device)[None, :] <= torch.arange(n - t, n, device=device)[:, None]
    mask[:, : min(n, 5)] = False
    return q, k, v, mask[None, None]


def check(args, eps):
    q, k, v, mask = args
    h = k.size(1)
    r = q.size(1) // h
    a, b, c, m = prefill_views.operands(*args)
    assert a.shape == (h, r, q.size(2), q.size(3))
    assert m.shape == (h, 1, q.size(2), k.size(2))
    if r > 1:
        assert b.stride(1) == c.stride(1) == 0
    if h > 1:
        assert m.stride(0) == 0
    for new, old in zip((a, b, c, m), args, strict=True):
        assert new.untyped_storage().data_ptr() == old.untyped_storage().data_ptr()
    expected = grouped(q, k, v, mask, scale=0.13)
    got = prefill_views.attention(q, k, v, mask, scale=0.13)
    assert got.shape == expected.shape and got.is_contiguous()
    torch.testing.assert_close(got, expected, rtol=eps, atol=eps)
    # Changing a masked key or value must not change any output.
    k[:, :, :5].fill_(30)
    v[:, :, :5].fill_(-19)
    torch.testing.assert_close(
        prefill_views.attention(q, k, v, mask, scale=0.13), got, rtol=0, atol=0
    )


@pytest.mark.parametrize("h,r", [(1, 1), (4, 1), (3, 2), (4, 4)])
@pytest.mark.parametrize("n,t", [(13, 13), (65, 8), (255, 2)])
def test_broadcast(h, r, n, t):
    check(draw(h, r, n, t, 16, "cpu", torch.float32), 1.0e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("n,t", [(256, 256), (4096, 256), (555, 43)])
def test_cuda(n, t):
    check(draw(4, 4, n, t, 256, "cuda", torch.bfloat16), 0.005)


def test_wrong_batch_mask_queries_and_scale_are_rejected():
    q, k, v, m = draw(4, 4, 511, 128, 64, "cpu", torch.float32)
    for args in [
        (q, k, v, None),
        (q, k, v, m.float()),
        (q[0], k, v, m),
        (q, k, v[..., 1:], m),
        (q[:, :, :1], k, v, m[:, :, :1]),
        (q[:, :-1], k, v, m),
        (q.double(), k, v, m),
        (q, k, v, m[..., 1:]),
        (q.expand(2, -1, -1, -1), k, v, m),
        tuple(a.expand(2, -1, -1, -1) for a in (q, k, v, m)),
    ]:
        with pytest.raises(ValueError):
            prefill_views.operands(*args)
    with pytest.raises(ValueError):
        prefill_views.attention(q, k, v, m, scale=float("nan"))
