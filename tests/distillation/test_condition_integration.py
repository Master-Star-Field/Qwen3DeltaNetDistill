"""Verify the paired objective on a tiny WRR with the actual Qwen full-attention path."""

import pytest
from occ_distill.models.full_width import FullWidthDecoder
from occ_distill.training.policy_probe import choose_params
from occ_distill.training.condition_transfer import pack, rate, update, readout, next_logits

import torch

from test_loop_inference import local_kernels as local_kernels


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA mixed precision")
def test_paired_gradient_and_last_position(local_kernels):
    blocks, _, _ = local_kernels
    cfg = blocks.Qwen3_5TextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        vocab_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [2, 3, 3],
        },
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(111)
    model = blocks.Qwen3_5TextModel(cfg)
    model.layers = torch.nn.ModuleList([FullWidthDecoder(model.layers[0], "wrr"), model.layers[3]])
    model.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
    model.layers[0].address.float()
    options = {"update_groups": [0], "context_chunk": 8, "clip": 0.2, "kl_weight": 0.04}
    params = choose_params(model, options)
    for p in params.values():
        p.data = p.data.float()
        p.requires_grad_(True)
    options["gradient_clip"] = 0.5
    row = dict(
        ids=[[2, 6, 9, 14], [1, 4, 5, 8, 2, 7], [5, 7, 9], [7, 2, 4, 5, 2]], choices=[11, 28]
    )
    batch = pack([row], 0, 16, "cuda")
    with torch.no_grad():
        grouped = next_logits(model, batch)
        other = next_logits(model, pack([row], 17, 16, "cuda"))
        torch.testing.assert_close(grouped, other, rtol=0.01, atol=0.003)
        for i, seq in enumerate(row["ids"]):
            raw = next_logits(model, pack([{**row, "ids": [seq] * 4}], 0, len(seq), "cuda"))
            torch.testing.assert_close(grouped[0, i], raw[0, 0], rtol=0.03, atol=0.014)
    before = {k: p.clone() for k, p in params.items()}
    oracle = grouped.detach().clone()
    oracle[0, :2, 11] += 12.0
    oracle[0, 2:, 28] += 12.0
    opt = torch.optim.AdamW(params.values(), lr=1e-5, weight_decay=0)
    out = update(model, params, opt, batch, oracle, options, 8, 0.5)
    assert out["gradient_norm"] > 0 and out["gate"] == 1 and out["loss"] > 0
    assert all(not torch.equal(p, before[k]) for k, p in params.items())
    assert all(p.grad is None for p in model.parameters())
    assert readout(oracle, batch[2])["whole"].item() == 1.0


def test_condition_schedule_and_padding():
    row = dict(ids=[[1, 4], [5, 6, 7], [6], [8, 2]], choices=[7, 12])
    ids, lens, labels = pack([row], 90, 4, "cpu")
    assert ids.tolist() == [[1, 4, 90, 90], [5, 6, 7, 90], [6, 90, 90, 90], [8, 2, 90, 90]]
    assert lens.tolist() == [2, 3, 1, 2] and labels.tolist() == [[7, 12]]
    with pytest.raises(ValueError):
        pack([row], 0, 2, "cpu")
    with pytest.raises(ValueError):
        rate(0)
    assert rate(8) == 1e-5 and abs(rate(128) - 2.0e-6) < 1.0e-16
