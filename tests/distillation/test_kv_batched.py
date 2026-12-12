"""Dispatch and gate for the follow-up single-vs-batch attention test."""

import json
from types import SimpleNamespace
from pathlib import Path

import pytest
from occ_distill.evaluation.kv_probe import (
    GRID,
    EXTRA,
    BATCHED,
    ADAPTIVE,
    EXTENDED,
    compare,
    prompts,
    settings,
    validate,
)
from occ_distill.evaluation.kv_layout import BATCHED_KEY, install, capacity, batched_route

import torch


def test_new_design_keeps_prior_control():
    profile = json.loads(Path("configs/distillation/kv_batched.json").read_text())
    validate(profile, "kv_batched")
    assert settings("kv_batched") == (EXTENDED, BATCHED, ADAPTIVE)
    assert len(EXTENDED) == 8 and sum(b for _, b, _ in EXTENDED) == 78
    assert [r for r in EXTENDED if r not in EXTRA] == list(GRID)
    with pytest.raises(ValueError):
        validate(profile)
    with pytest.raises(ValueError):
        settings("other")
    profile["kv"]["threshold"] = 7
    with pytest.raises(ValueError):
        validate(profile, "kv_batched")
    pool = list(range(65536))
    for k in EXTENDED:
        start = EXTRA.get(k, 0)
        x = prompts(pool[start:], *k)
        assert [r[0] for r in x] == [start + i * 1000 for i in range(k[1])]


@pytest.mark.parametrize("size", [1, 2, 4, 7, 8, 9, 16, 32])
def test_route(size):
    assert batched_route(size, 1) == "standard"
    assert batched_route(size, 256) == ("grouped" if size >= 8 else "standard")
    for invalid in [True, 0, -1, 8.0]:
        with pytest.raises(ValueError):
            batched_route(invalid, size)


def fake():
    result = {}
    for name in BATCHED:
        rows = []
        for t, b, d in EXTENDED:
            cap = capacity(t, 256, 2048)
            peak = (50 if name == "standard" else 38) * 2**30
            v = dict(
                case=[t, b, d],
                prompt_sha256="b" * 64,
                capacity_tokens=cap,
                kv_reserved_bytes=cap * b * 32768,
                kv_used_bytes=(t + 255) * b * 32768,
                recurrent_bytes=500,
                finite_final_logits=True,
                batch_released_before_reset=True,
                graph_already_captured=False,
                warmup_prefill_peak_bytes=peak,
                capture_peak_bytes=2,
                peak_allocated_bytes=peak - 10,
                scenario_peak_allocated_bytes=peak,
                warmup_decode_peak_bytes=5,
                decode_tokens_per_second=100.0,
                ttft_p50_ms=50.0,
                generated_tokens_per_request=256,
                repetitions=2,
                tokens=[[[16] * 256 for _ in range(b)] for _ in range(2)],
            )
            if name == "batched":
                v["routes"] = [batched_route(b, t)] * 8
            rows.append(v)
        result[name] = rows
    return result


def test_keep_both_gates():
    x = fake()
    assert compare(x, "kv_batched")["batched"]["eligible"]
    rows = x["batched"]
    for i in (0, 1, 2):
        rows[i]["ttft_p50_ms"] = 56
    y = compare(x, "kv_batched")["batched"]
    assert y["ttft"] == 1.0 and not y["eligible"] and not y["prior_eligible"]
    x = fake()
    x["batched"][5]["tokens"][1][0][255] = 12
    y = compare(x, "kv_batched")["batched"]
    assert y["changed"] == 1 and not y["eligible"] and y["prior_eligible"]
    x["batched"][0]["routes"][0] = "grouped"
    with pytest.raises(ValueError):
        compare(x, "kv_batched")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@torch.inference_mode()
def test_identical_input_native_and_routed(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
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
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    attn = hf.Qwen3_5Attention(cfg, layer_idx=0).eval().to(device=device, dtype=dtype)
    model = SimpleNamespace(layers=[SimpleNamespace(block_type="full_attention", self_attn=attn)])
    probes = []
    for b, t in [(1, 13), (4, 16), (8, 13), (8, 1), (32, 13)]:
        x = torch.randn(b, t, 64, dtype=dtype, device=device)
        c = torch.ones(b, t, 8, dtype=dtype, device=device)
        mask = torch.ones(b, 1, t, t, dtype=torch.bool, device=device).tril()
        ref = attn(x, position_embeddings=(c, c * 0), attention_mask=mask)[0]
        probes.append((x, c, mask, ref))
    assert install(model, batched=True) == 1 and cfg._attn_implementation == "sdpa"
    assert attn.config._attn_implementation == BATCHED_KEY
    for x, c, mask, ref in probes:
        attn.occ_prefill_routes.clear()
        actual = attn(x, position_embeddings=(c, c * 0), attention_mask=mask)[0]
        b, t = x.shape[:2]
        route = batched_route(b, t)
        assert attn.occ_prefill_routes == (set() if t == 1 else {route})
        if route == "standard":
            assert torch.equal(actual, ref)
        else:
            assert torch.isfinite(actual).all()
            assert (actual.float() - ref.float()).norm() / ref.float().norm() < 0.005
