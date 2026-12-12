"""Conditional, post-selection physical sharing study. No data downloads or network."""

import json
from pathlib import Path

import pytest
from occ_distill.evaluation import shared_accel, runtime_trial, full_w6_export
from occ_distill.evaluation import common_runtime as trial
from occ_distill.evaluation.transfer_suite import validate


def source():
    return json.loads(Path("configs/distillation/shared_split_vocab.json").read_text())


def setup_case(low=True):
    six = (
        dict(raw_sha256="1" * 64, weights_sha256="3" * 64, plan_sha256=full_w6_export.PLAN)
        if low
        else None
    )
    return trial.configure(source(), seal="0" * 64, plan="8" * 64, six=six)


@pytest.mark.parametrize("low", [True, False])
def test_shared_reuses_a_frozen_plan_but_never_tunes_its_teacher(monkeypatch, low):
    cfg = setup_case(low)
    assert validate(cfg) == {}
    assert trial.restore(cfg) == source()
    assert [runtime_trial.mode(cfg, k) for k in cfg["models"]] == [
        "native",
        "native",
        "prefix_arena",
        "prefix_arena",
    ]
    for k in ["OCC", "Tuned"]:
        monkeypatch.setattr(runtime_trial, "memory", lambda m: runtime_trial.WEIGHTS)
        teacher = runtime_trial.apply(None, cfg, k)
        assert teacher["receipt"] is None and teacher["after"] == 8411502848
        assert runtime_trial.apply(None, cfg, k, teacher) == teacher
        with pytest.raises(ValueError):
            trial.apply(None, cfg, k, None)
    expected = 4723996960 if not low else 3676076320
    receipt = cfg["frozen"]["receipt"]
    monkeypatch.setattr(shared_accel.frozen_student, "replay", lambda m, c: receipt)
    monkeypatch.setattr(shared_accel, "digest", lambda m: receipt["baseline"])
    monkeypatch.setattr(shared_accel, "install", lambda m, p, verify: [1] * 48 if verify else [])
    monkeypatch.setattr(shared_accel, "memory", lambda m: receipt["after"])
    monkeypatch.setattr(trial, "memory", lambda m: expected)
    sig = cfg["runtime"]["physical"]["six"]

    def verify_six(model, verify):
        assert low
        return sig, ([2] * 56 if verify else [])

    monkeypatch.setattr(full_w6_export, "install", verify_six)
    for k in ["Loop", "Packed"]:
        result = runtime_trial.apply(None, cfg, k)
        assert result["after"] == expected
        assert result["receipt"] == receipt and result["shared"]["receipt"] == receipt
        assert len(result["shared"]["checks"]) == 48
        assert ("operators" in result) == low
        assert result == runtime_trial.apply(None, cfg, k, result)
        result["cache"] = "batched"
        with pytest.raises(ValueError):
            runtime_trial.apply(None, cfg, k, result)
    if low:
        monkeypatch.setattr(full_w6_export, "install", lambda m, verify: ({}, [2] * 56))
        with pytest.raises(ValueError):
            runtime_trial.apply(None, cfg, "Packed")


@pytest.mark.parametrize(
    "path,value",
    [
        (("runtime", "physical", "seal"), ""),
        (("runtime", "physical", "source"), 51),
        (("runtime", "physical", "profile", "source"), 45),
        (("runtime", "physical", "plan"), "na"),
        (("runtime", "physical", "decode", "digest"), "f" * 64),
        (("runtime", "physical", "six", "plan_sha256"), "b" * 64),
        (("runtime", "physical", "six", "raw_sha256"), ""),
        (("runtime", "cache"), "prefix"),
        (("runtime", "quantum"), 2048),
        (("runtime", "matched"), {}),
        (("acceleration",), {}),
        (("selection",), {}),
        (("calibration",), {}),
        (("attribution",), {}),
        (("models", "Tuned"), {}),
        (("models", "Packed", "training.pt"), "e" * 64),
        (("frozen", "origin"), 45),
    ],
)
def test_no_extra_calibration_or_other_arms(path, value):
    cfg = setup_case()
    t = cfg
    for attr in path[:-1]:
        t = t[attr]
    t[path[-1]] = value
    with pytest.raises(ValueError):
        validate(cfg)
