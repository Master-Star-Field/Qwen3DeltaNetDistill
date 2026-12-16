import json
import importlib
from pathlib import Path

import pytest
from occ_distill.runtime.io import sha256
from occ_distill.training.loop_recovery import (
    depth_safe,
    check_profile,
    learning_rate,
    select_trained,
    source_identity,
)

import torch

PROJECT = Path(__file__).resolve().parents[2]


def test_profile_is_complete_and_cannot_select_an_untrained_checkpoint():
    cfg = json.loads((PROJECT / "configs/distillation/relaxed_loop_delta.json").read_text())
    manifest = {
        "gsm8k_rows": 0,
        "splits": {
            name: {"records": records, "tokens": tokens}
            for name, (records, tokens) in cfg["budget"].items()
        },
    }
    check_profile(cfg, manifest)
    assert learning_rate(cfg, 1) < learning_rate(cfg, cfg["warmup_steps"])
    assert learning_rate(cfg, 256) == pytest.approx(cfg["learning_rate"] * 0.1)
    with pytest.raises(ValueError):
        check_profile({**cfg, "active_groups": [1, 2, 3]}, manifest)
    with pytest.raises(ValueError):
        check_profile(cfg, {**manifest, "gsm8k_rows": 1})
    base = {"kl": 0.01, "ce": 1.77, "hidden_nmse": 0.001}
    with pytest.raises(ValueError):
        select_trained({0: base}, base, 0.01)
    with pytest.raises(ValueError):
        select_trained({128: {**base, "kl": float("nan")}}, base, 0.01)
    low_kl = {**base, "kl": 0.001, "ce": 2.0}
    assert select_trained({64: base, 128: low_kl}, base, 0.01) == (64, True)
    assert select_trained({128: low_kl}, base, 0.01) == (128, False)
    assert depth_safe(base, {**base, "ce": 1.771}, cfg)
    assert not depth_safe(base, {**base, "kl": 0.02}, cfg)


def test_pinned_teacher_shards_checked_by_content(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text("{}")
    shard = tmp_path / "model-0001.safetensors"
    shard.write_bytes(b"fixture")
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"a": shard.name}}))
    pin = {
        "teacher_revision": tmp_path.name,
        "teacher_config_sha256": sha256(cfg),
        "teacher_index_sha256": sha256(index),
        "teacher_shards": {shard.name: sha256(shard)},
    }
    assert source_identity(tmp_path, pin) == pin["teacher_shards"]
    shard.write_bytes(b"different")
    with pytest.raises(ValueError, match="pinned Hub"):
        source_identity(tmp_path, pin)


def test_paired_latency_rejects_mismatched_prompts_and_live_teacher(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT / "scripts/distillation"))
    module = importlib.import_module("verify_loop_run")
    memory = {"live_before_load_bytes": 0, "gpu": "fixture"}
    shared = {
        "ttft_p50_ms": 3.0,
        "itl_p50_ms": 2.1,
        "decode_tokens_per_second": 10.1,
        "scenario_peak_allocated_bytes": 1000,
        "warmup_prefill_peak_bytes": 950,
        "capture_peak_bytes": 990,
        "warmup_decode_peak_bytes": 1000,
        "peak_allocated_bytes": 980,
        "live_before_prefill_bytes": 840,
        "graph_already_captured": False,
        "batch_released_before_reset": True,
        "repetitions": 3,
        "finite_final_logits": True,
    }
    data = {
        "protocol": {
            "ttft_repetitions": 3,
            "scenario_isolation": "release_batch_before_peak_reset_v2",
        },
        "model_memory": {n: dict(memory) for n in ("OCC", "Full")},
        "rows": [
            {
                **shared,
                "model": model,
                "batch": 1,
                "prompt_tokens": length,
                "generated_tokens_per_request": 256,
                "prompt_sha256": str(length),
            }
            for model in ("OCC", "Full")
            for length in (512, 4096, 16384, 32768)
        ],
        "stability": [
            {
                **shared,
                "model": model,
                "prompt_tokens": length,
                "batch": 1,
                "prompt_sha256": str(length),
                "generated_tokens_per_request": 2048,
            }
            for model in ("OCC", "Full")
            for length in (4096, 32768)
        ],
    }
    module.verify_latency(data, [1])
    data["stability"][-1]["live_before_prefill_bytes"] = 950
    with pytest.raises(ValueError, match="Stale batch"):
        module.verify_latency(data, [1])
    data["stability"][-1]["live_before_prefill_bytes"] = 840
    data["rows"][3]["graph_already_captured"] = True
    with pytest.raises(ValueError, match="Stale batch"):
        module.verify_latency(data, [1])
    data["rows"][3]["graph_already_captured"] = False
    data["stability"][-1]["prompt_sha256"] = "changed"
    with pytest.raises(ValueError, match="Stability workloads"):
        module.verify_latency(data, [1])
    data["stability"][-1]["prompt_sha256"] = "32768"
    data["model_memory"]["Full"]["live_before_load_bytes"] = 2**30
    with pytest.raises(ValueError, match="live allocation"):
        module.verify_latency(data, [1])
    data["model_memory"]["Full"]["live_before_load_bytes"] = 0
    data["rows"][-1]["prompt_sha256"] = "changed"
    with pytest.raises(ValueError, match="workloads differ"):
        module.verify_latency(data, [1])


def test_mc2_tolerates_roundoff_but_not_invalid_scores(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(PROJECT / "scripts/distillation"))
    module = importlib.import_module("wrr_quality_gate")
    (tmp_path / "Full").mkdir()
    path = tmp_path / "Full/tinyTruthfulQA.json"
    for score in (1.0000000000000002, float("nan"), 1.01):
        data = {
            "model": "Full",
            "suite": "tinyTruthfulQA",
            "score": score,
            "records": [{"id": 83, "score": score}],
        }
        path.write_text(json.dumps(data))
        if score == 1.0000000000000002:
            assert module.load_scores(tmp_path, "tinyTruthfulQA", "Full", 1)[1] == score
        else:
            with pytest.raises(ValueError):
                module.load_scores(tmp_path, "tinyTruthfulQA", "Full", 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_graph_releases_pools():
    assert hasattr(torch.cuda.CUDAGraph, "reset")
