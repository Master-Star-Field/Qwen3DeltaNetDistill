"""Audit fault injection for cache size, continued tokens and measurement controls."""

import copy
import json
from pathlib import Path

import yaml
import pytest
from occ_distill.evaluation.kv_layout import capacity
from occ_distill.evaluation.prefix_probe import (
    GRID,
    BUDGET,
    REPEATS,
    VARIANTS,
    compare,
    validate,
    bytes_for,
)
from occ_distill.evaluation.prefix_verify import differences
from occ_distill.evaluation.transfer_suite import validate as check_cfg

import torch


def grid():
    out = {}
    for name, (_, q) in VARIANTS.items():
        rows = []
        for case in GRID:
            length, batch, delta = case
            size = capacity(length, BUDGET, q)
            peak = (50 if name == "bounded" else 38) * 2**30
            rows.append(
                dict(
                    case=list(case),
                    prompt_sha256="b" * 64,
                    capacity_tokens=size,
                    kv_reserved_bytes=bytes_for(batch, size, length, name),
                    kv_prefix_tokens=length if name == "kv8" else 0,
                    kv_used_bytes=bytes_for(batch, length + BUDGET - 1, length, name),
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
                    generated_tokens_per_request=BUDGET,
                    repetitions=REPEATS,
                    tokens=[[[16] * BUDGET for _ in range(batch)] for _ in range(REPEATS)],
                )
            )
        out[name] = rows
    return out


def test_lock():
    cfg = json.loads(Path("configs/distillation/prefix_coverage.json").read_text())
    validate(cfg)
    check_cfg(cfg)
    spec = yaml.safe_load(Path("cryri_runs/prefix_coverage.yaml").read_text())
    assert spec["cloud"]["description"] == "annekov_sid_noise_test_37"
    assert spec["container"]["environment"]["COMET_MODE"] == "online"
    assert spec["container"]["command"].strip().endswith("run_paired_transfer.sh prefix_coverage")
    for field in ("prefix_study", "active_groups", "controls"):
        bad = copy.deepcopy(cfg)
        bad.pop(field)
        with pytest.raises((KeyError, ValueError)):
            check_cfg(bad)
    for name in ["KV8", "Loop"]:
        bad = copy.deepcopy(cfg)
        bad["models"][name]["training.pt"] = "0" * 64
        with pytest.raises(ValueError):
            check_cfg(bad)


def test_bytes_match_allocation():
    assert bytes_for(32, 33024, 32768, "kv8") == 16.75 * 2**30
    assert bytes_for(32, 33024, 32768, "bounded") == 32.25 * 2**30
    assert bytes_for(1, 128, 65, "kv8") == 32768 * (64 + 33)
    with pytest.raises(ValueError):
        bytes_for(1, 127, 128, "bounded")


def test_dynamic_eligibility():
    data = grid()
    assert compare(data)["kv8"]["performance_gate"]
    for row in data["kv8"]:
        row["tokens"][0][0][7] = 99
    result = compare(data)["kv8"]
    assert result["changed"] == 5 and result["rows"][0]["earliest"] == 7
    assert result["performance_gate"]
    for row in data["kv8"]:
        row["decode_tokens_per_second"] = 89
    assert not compare(data)["kv8"]["performance_gate"]


@pytest.mark.parametrize(
    "key",
    [
        "kv_prefix_tokens",
        "capacity_tokens",
        "kv_reserved_bytes",
        "kv_used_bytes",
        "recurrent_bytes",
        "scenario_peak_allocated_bytes",
        "generated_tokens_per_request",
        "repetitions",
    ],
)
def test_corrupt(key):
    data = grid()
    data["kv8"][2][key] += 1
    with pytest.raises(ValueError):
        compare(data)


def test_tolerance():
    a = torch.ones(2, 1, 1, 128, dtype=torch.bfloat16)
    assert differences(a, a)["relative"] == 0
    for b in (a * 1.03, a * torch.nan, a * torch.inf):
        with pytest.raises(ArithmeticError):
            differences(a, b)
    bad = a.clone()
    bad[0, 0, 0, 0] += 0.04
    with pytest.raises(ArithmeticError):
        differences(bad, a)
