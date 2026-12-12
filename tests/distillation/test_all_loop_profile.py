"""Lock the matched 4/8-group comparison and the independent post-training procedure."""

import json
from pathlib import Path

import yaml
from occ_distill.training.loop_recovery import check_profile


def test_all_loop_equal_budget():
    root = Path(__file__).resolve().parents[2]
    base = json.loads((root / "configs/distillation/relaxed_loop_delta.json").read_text())
    new = json.loads((root / "configs/distillation/loop_all.json").read_text())
    assert base["active_groups"] == [3, 4, 6, 7]
    assert new == {**base, "active_groups": list(range(8)), "minimum_free_gib": 42}
    assert new["validate_steps"] == [64, 128, 256]
    assert new["budget"] == {"train": [256, 683848], "validation": [34, 107590]}
    check_profile(
        new,
        {
            "gsm8k_rows": 0,
            "splits": {k: dict(records=n, tokens=t) for k, (n, t) in new["budget"].items()},
        },
    )
    launch = yaml.safe_load((root / "cryri_runs/loop_all.yaml").read_text())
    assert launch["cloud"]["description"] == "annekov_sid_noise_test_26"
    env = launch["container"]["environment"]
    assert env["OCC_LOOP_PROFILE"] == "loop_all" and env["COMET_MODE"] == "online"
    assert launch["container"]["command"].strip() == "bash scripts/distillation/run_relaxed_loop.sh"
    shell = (root / "scripts/distillation/run_relaxed_loop.sh").read_text()
    assert (
        "OCC_LOOP_PROFILE:-relaxed_loop_delta" in shell and "relaxed_loop_delta|loop_all)" in shell
    )
    assert "--models OCC,Full --suites tiny,ruler" in shell and "--non-agent" in shell
    assert "--stage latency" in shell and "--stage quality" in shell
