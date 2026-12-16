import json
from types import SimpleNamespace
from pathlib import Path

import pytest
from occ_distill.evaluation import views_probe as probe
from occ_distill.evaluation import prefix_attention

import torch


def case(variant):
    base = dict(weight_bytes=5118523680, gpu="H100", torch="a", tile=256, receipt={})
    is_view = variant == "view"
    rows = [
        dict(
            prompt_tokens=n,
            batch=1,
            repetitions=3,
            finite_final_logits=True,
            prompt_sha256=str(n),
            generated_tokens_per_request=256,
            calls=[int(is_view) * 4 * (n // 256)] * 8,
            tokens=[[[1] * 256] for _ in range(3)],
            ttft_p50_ms=90.0 if is_view else 100.0,
            scenario_peak_allocated_bytes=6000000000 + int(is_view) * 128 * 2**20,
        )
        for n in probe.GRID
    ]
    kernels = [] if is_view else [dict(bits=0, relative=0.0) for _ in range(12)]
    return dict(base, variant=variant, rows=rows, kernels=kernels)


def test_pinned_contract():
    cfg = json.loads(Path("configs/distillation/views_probe.json").read_text())
    old = json.loads(Path("configs/distillation/cache_replay.json").read_text())
    assert probe.validate(cfg) == old
    cfg["runtime"]["quantum"] = 2048
    with pytest.raises(ValueError):
        probe.validate(cfg)
    cfg = dict(old, views_trial=dict(probe.TRIAL, tokens=255))
    with pytest.raises(ValueError):
        probe.validate(cfg)


@torch.inference_mode()
def test_attention_routing_has_no_decode_and_batch_side_effects():
    layers = [
        SimpleNamespace(
            block_type="full_attention",
            self_attn=SimpleNamespace(num_key_value_groups=4, training=False),
        )
        for _ in range(8)
    ]
    model = SimpleNamespace(training=False, layers=layers)
    attn = probe.route(model, "view")[0]
    with pytest.raises(ValueError):
        probe.route(model, "view")
    for b, t in [(1, 8), (2, 8), (1, 1)]:
        k, v = [torch.randn(b, 4, 16, 16) for _ in range(2)]
        q = torch.randn(b, 16, t, 16)
        mask = torch.ones(b, 1, t, 16, dtype=torch.bool)
        y, _ = prefix_attention._attention(attn, q, k, v, mask)
        z = probe.grouped(q, k, v, mask).transpose(1, 2).contiguous()
        torch.testing.assert_close(y, z)
        assert attn.occ_view_calls == 1
    assert all(v.self_attn.occ_view_calls == 0 for v in layers[1:])


def test_recommendation_is_tied_to_tokens_high_water_and_speed():
    serial, view = map(case, probe.LABELS)
    assert probe.compare(serial, view)["eligible"]
    for field, val in [
        ("scenario_peak_allocated_bytes", 6000000000 + 128 * 2**20 + 1),
        ("ttft_p50_ms", 90.001),
    ]:
        view = case("view")
        view["rows"][-1][field] = val
        assert not probe.compare(serial, view)["eligible"]
    view = case("view")
    view["rows"][-2]["ttft_p50_ms"] = 100.0001
    assert not probe.compare(serial, view)["eligible"]
    view = case("view")
    view["rows"][2]["tokens"][2][0][-1] = 14
    assert not probe.compare(serial, view)["eligible"]
    view = case("view")
    serial["kernels"][6]["bits"] = 1
    assert not probe.compare(serial, view)["eligible"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("calls", [0] * 8),
        ("batch", 2),
        ("prompt_sha256", "x"),
        ("repetitions", 2),
        ("prompt_tokens", 511),
        ("tokens", [[[0] * 256]]),
        ("generated_tokens_per_request", 64),
        ("ttft_p50_ms", float("inf")),
        ("finite_final_logits", False),
    ],
)
def test_bad_provenance(field, value):
    a, b = map(case, probe.LABELS)
    b["rows"][0][field] = value
    with pytest.raises(ValueError):
        probe.compare(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_both_attention_methods_have_samples():
    for s, t in [(256, 256), (555, 43), (4096, 256)]:
        r = probe.kernel(s, t, True, samples=2)
        assert r["relative"] < 0.005
        for method in probe.LABELS:
            assert min(r["samples_ms"][method]) > 0 and min(r["scratch"][method]) > 0
