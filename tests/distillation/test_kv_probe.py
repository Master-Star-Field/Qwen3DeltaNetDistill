"""Audit fault injection for cache size, continued tokens and measurement controls."""

import copy
import json
from pathlib import Path

import pytest
from occ_distill.evaluation.kv_probe import (
    GRID,
    BUDGET,
    REPEATS,
    VARIANTS,
    compare,
    prompts,
    validate,
)
from occ_distill.evaluation.kv_layout import capacity


def grid():
    out = {}
    for name, (_, q) in VARIANTS.items():
        rows = []
        for case in GRID:
            length, batch, delta = case
            size = capacity(length, BUDGET, q)
            peak = (50 if name == "standard" else 38) * 2**30
            rows.append(
                dict(
                    case=list(case),
                    prompt_sha256="b" * 64,
                    capacity_tokens=size,
                    kv_reserved_bytes=size * batch * 32768,
                    kv_used_bytes=(length + BUDGET - 1) * batch * 32768,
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


def test_measurement_lock():
    cfg = json.loads(Path("configs/distillation/kv_probe.json").read_text())
    validate(cfg)
    cfg["kv"]["grid"][0][-1] = 1
    with pytest.raises(ValueError):
        validate(cfg)
    with pytest.raises(ValueError):
        prompts([], 512, 1, 0)
    pool = list(range(65536))
    for case in GRID:
        x = prompts(pool, *case)
        assert len(x) == case[1] and len(x[-1]) == case[0] - (case[1] - 1) * case[2]
        assert x[-1][0] == (case[1] - 1) * 1000


def test_comparison():
    table = grid()
    a = compare(table)
    assert a["grouped"]["eligible"] and a["bounded"]["eligible"]
    assert a["bounded"]["rows"][-1]["saved_cache"] == 1792 * 2**20
    assert a["grouped"]["rows"][-1]["saved_cache"] == 0
    table["bounded"][-1]["tokens"][0][15][64] = 99
    b = compare(table)
    assert b["bounded"]["rows"][-1]["earliest"] == 64
    assert not b["bounded"]["eligible"] and b["grouped"]["eligible"]
    table["standard"][0]["tokens"][1][0][0] = 42
    assert not compare(table)["grouped"]["eligible"]


@pytest.mark.parametrize(
    "value",
    [
        "prompt_sha256",
        "capacity_tokens",
        "kv_used_bytes",
        "recurrent_bytes",
        "kv_reserved_bytes",
        "scenario_peak_allocated_bytes",
        "batch_released_before_reset",
        "finite_final_logits",
        "repetitions",
    ],
)
def test_corrupt_evidence(value):
    rows = copy.deepcopy(grid())
    rows["grouped"][0][value] = 0
    with pytest.raises(ValueError):
        compare(rows)
