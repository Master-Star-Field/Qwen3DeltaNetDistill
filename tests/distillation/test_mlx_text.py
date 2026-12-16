import pytest
from occ_distill.evaluation.mlx_text import unpack, recover, shifted, dequantize

import torch


@pytest.mark.parametrize("bits", [4, 6, 8])
def test_reference_bitstream(bits):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(11)
    q = torch.randint(0, 1 << bits, (13, 192), dtype=torch.int32)
    mask = (1 << 32) - 1
    data = []
    for values in q.tolist():
        value = sum(v << (i * bits) for i, v in enumerate(values))
        data.append([(value >> j) & mask for j in range(0, len(values) * bits, 32)])
    p = torch.tensor(data, dtype=torch.uint32).to(device)
    assert torch.equal(unpack(p, bits).cpu().int(), q)
    s = torch.randn(13, 3, dtype=torch.bfloat16, device=device)
    b = torch.randn_like(s)
    expected = (
        q.to(device).reshape(13, 3, 64).float() * s[..., None].float() + b[..., None].float()
    ).to(s.dtype)
    assert torch.equal(dequantize(p, s, b, bits), expected.flatten(1))
    with pytest.raises(ValueError):
        dequantize(p, s[:, 1:], b, bits)


def test_exact_mlx_norm_scale():
    x = torch.linspace(0.003, 5, 257).bfloat16()
    for k in (
        "norm.weight",
        "layers.0.input_layernorm.weight",
        "layers.3.self_attn.q_norm.weight",
        "layers.3.self_attn.k_norm.weight",
        "layers.5.post_attention_layernorm.weight",
    ):
        assert shifted(k)
        assert torch.equal((recover(x, k) + 1), x.float())
    assert recover(x, "layers.0.linear_attn.norm.weight") is x
    a = torch.randn(8192, 4, 1, dtype=torch.bfloat16)
    assert recover(a, "layers.0.linear_attn.conv1d.weight").shape == (8192, 1, 4)
    with pytest.raises(ValueError):
        unpack(torch.zeros(3, 12, dtype=torch.uint32), 5)
