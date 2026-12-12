import json
from pathlib import Path

import pytest
from occ_distill.training.depth_bridge import MODES, GROUPS, choose, verify_config


def test_select_before_holdout():
    trials = {}
    for mode in MODES:
        for g in GROUPS:
            for d in range(3):
                trials[f"{mode}-{g}-{d}"] = dict(
                    group=g,
                    depth=d,
                    mode=mode,
                    passed=mode == "ridge" and d > 0,
                    scores={"kl": d / 10, "ce": g, "hidden_nmse": 1 / g},
                )
    assert choose(trials) == {"skip": ["skip-7-0"], "ridge": ["ridge-7-0", "ridge-7-1"]}
    trials["ridge-7-0"]["passed"] = True
    assert choose(trials)["ridge"] == ["ridge-7-0"]
    del trials["skip-7-2"]
    with pytest.raises(ValueError):
        choose(trials)


def test_pinned_depth_plan():
    folder = Path(__file__).resolve().parents[2] / "configs/distillation"
    cfg = json.loads((folder / "depth_bridge.json").read_text())
    before = json.loads((folder / "relaxed_loop_delta.json").read_text())
    verify_config(cfg)
    assert before["depth_tolerance"] == cfg["depth_tolerance"]
    with pytest.raises(ValueError):
        verify_config({**cfg, "depth_tolerance": {"kl": 1e-2}})
    with pytest.raises(ValueError):
        verify_config({**cfg, "bridge": dict(cfg["bridge"], tokens=128)})
