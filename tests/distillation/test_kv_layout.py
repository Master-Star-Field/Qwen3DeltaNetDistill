"""Mask, group order, decode, no-padding optimization and GQA dispatch invariants."""

from types import SimpleNamespace

import pytest
from occ_distill.evaluation.kv_layout import KEY, grouped, install, capacity, can_align

import torch
import torch.nn.functional as F


def test_capacity():
    for width in (1, 127, 128, 512, 2047, 2048, 2049, 4096, 32768, 32769):
        for count in (0, 1, 8, 128, 256, 512, 2048):
            for size in (128, 2048):
                got = capacity(width, count, size)
                assert width + count <= got < width + count + size and got % size == 0
    assert capacity(32768, 256, 2048) - capacity(32768, 256, 128) == 1792
    for args in ((1, 1, 1), (0, 128, 128), (1, -1, 128), (1, 1, 128.0)):
        with pytest.raises(ValueError):
            capacity(*args)
    assert can_align("aligned", [16, 16]) and not can_align("aligned", [1, 1])
    assert not can_align("aligned", [16, 17]) and not can_align("grouped", [16] * 16)


def attention_case(t, s, heads, count, d, device, dtype, padded):
    torch.manual_seed(321)

    def draw(n, seq):
        return torch.randn(2, seq, n, d, device=device, dtype=dtype).transpose(1, 2)

    q = draw(heads * count, t)
    k, v = (draw(heads, s + 17)[:, :, :s] for _ in range(2))
    stop = s if t != 1 else s - 9
    left = torch.tensor([0, 5 if padded else 0], device=device)
    mask = (
        torch.arange(s, device=device)[None, :]
        <= torch.arange(stop - t, stop, device=device)[:, None]
    )
    mask = mask[None, None, :, :] & (
        torch.arange(s, device=device)[None, None, None, :] >= left[:, None, None, None]
    )
    return q, k, v, mask


@pytest.mark.parametrize("t,s", [(1, 19), (5, 5), (5, 9), (7, 32)])
@pytest.mark.parametrize("count", [1, 2, 4])
def test_head_order_and_masks(t, s, count):
    for padded in [True, False]:
        q, k, v, mask = attention_case(t, s, 2, count, 8, "cpu", torch.float32, padded)
        ref = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(count, 1),
            v.repeat_interleave(count, 1),
            attn_mask=mask,
            scale=0.13,
        )
        torch.testing.assert_close(grouped(q, k, v, mask, scale=0.13), ref, atol=2e-6, rtol=1e-5)
        if not padded and t > 1:
            torch.testing.assert_close(
                grouped(q, k, v, None, scale=0.13), ref, atol=2e-6, rtol=1e-5
            )


def test_mask_rejections():
    q, k, v, mask = attention_case(1, 32, 2, 3, 8, "cpu", torch.float32, True)
    for wrong in (None, mask.float(), mask[:, 0], mask[..., :-1]):
        with pytest.raises(ValueError):
            grouped(q, k, v, wrong)
    with pytest.raises(ValueError):
        grouped(q[:, :5], k, v, mask)


@pytest.mark.parametrize("t,s", [(1, 256), (64, 64), (64, 258)])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@torch.inference_mode()
def test_bf16_cuda(t, s):
    for padded in (True, False):
        q, k, v, mask = attention_case(t, s, 4, 4, 256, "cuda", torch.bfloat16, padded)
        ref = F.scaled_dot_product_attention(
            q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1), attn_mask=mask
        )
        out = grouped(q, k, v, mask)
        assert torch.isfinite(out).all()
        assert (ref.float() - out.float()).norm() / ref.float().norm() < 0.005
        if (
            not padded
            and t > 1
            and torch.backends.cuda.can_use_flash_attention(
                torch.backends.cuda.SDPAParams(q, k, v, None, 0.0, False, True)
            )
        ):
            flash = grouped(q, k, v, None)
            assert (ref.float() - flash.float()).norm() / ref.float().norm() < 0.005


@torch.inference_mode()
def test_hf_layer_dispatch(monkeypatch):
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    cfg = hf.Qwen3_5TextConfig(
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        layer_types=["full_attention"],
    )
    cfg._attn_implementation = "sdpa"
    attn = hf.Qwen3_5Attention(cfg, layer_idx=0).eval()
    model = SimpleNamespace(layers=[SimpleNamespace(block_type="full_attention", self_attn=attn)])
    x = torch.randn(2, 13, 64)
    rope = (torch.ones(2, 13, 8), torch.zeros(2, 13, 8))
    mask = torch.ones(2, 1, 13, 13, dtype=torch.bool).tril()
    ref = attn(x, position_embeddings=rope, attention_mask=mask)[0]
    assert install(model) == 1 and cfg._attn_implementation == "sdpa"
    assert attn.config._attn_implementation == KEY
    for bias in (mask, None):
        torch.testing.assert_close(
            attn(x, position_embeddings=rope, attention_mask=bias)[0], ref, rtol=1e-5, atol=1.0e-6
        )
    with pytest.raises(ValueError):
        install(model)
