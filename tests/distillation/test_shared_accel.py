"""Lock the exact replay of a pre-existing, common storage model."""

import json
from pathlib import Path

import pytest
from occ_distill.evaluation.shared_accel import DESIGN, validate
from occ_distill.evaluation.transfer_suite import validate as validate_suite
from occ_distill.evaluation.fixed_partition import validate_plan


def profile():
    return json.loads(Path("configs/distillation/shared_split.json").read_text())


def test_vocabulary_replay_uses_the_same_anchors_and_plan(monkeypatch):
    from occ_distill.evaluation import shared_accel as runner

    c = profile()
    cfg = json.loads(Path("configs/distillation/shared_split_vocab.json").read_text())
    assert validate(cfg) == validate_suite(cfg) == {}
    assert cfg["acceleration"] == dict(DESIGN, source=51)
    assert cfg["decode_plan"] == c["decode_plan"]
    assert cfg["inputs"] == c["inputs"] and cfg["models"] == c["models"]
    raw = c["frozen"]["receipt"]
    receipt = cfg["frozen"]["receipt"]
    assert receipt["baseline"] == raw["core_sha256"]
    assert receipt["offsets"] == raw["offsets_sha256"]
    assert receipt["calibration_sha256"] == raw["calibration_sha256"]
    assert receipt["before"] == raw["after"]
    assert receipt["after"] == 4723996960
    for changed in [
        dict(cfg, acceleration=DESIGN),
        dict(cfg, frozen=c["frozen"]),
        dict(c, frozen=cfg["frozen"]),
    ]:
        with pytest.raises(ValueError):
            validate(changed)
    monkeypatch.setattr(
        runner.frozen_student, "replay", lambda m, config: config["frozen"]["receipt"]
    )
    monkeypatch.setattr(runner, "memory", lambda m: receipt["after"])
    monkeypatch.setattr(runner, "digest", lambda m: receipt["baseline"])
    monkeypatch.setattr(runner, "install", lambda m, plan, verify: [1] * 48 if verify else [])
    for label in ["Loop", "Packed"]:
        actual = runner.apply(None, cfg, label)
        assert actual["receipt"] == receipt and actual["after"] == 4723996960
        assert (len(actual["checks"]) == 48) == (label == "Packed")
        assert runner.apply(None, cfg, label, actual) == actual
    monkeypatch.setattr(runner, "digest", lambda m: "8" * 64)
    with pytest.raises(ValueError):
        runner.apply(None, cfg, "Packed")


def test_prior_codes_and_schedule_pinned():
    z = profile()
    assert z["frozen"]["receipt"]["after"] == 5339830560
    assert validate(z) == validate_suite(z) == {}
    assert z["acceleration"] == DESIGN
    assert len(validate_plan(z["decode_plan"])) == 15
    a = json.loads(Path("configs/distillation/partition_all.json").read_text())
    assert a["decode_plan"] == z["decode_plan"]
    src = json.loads(Path("configs/distillation/shared_transfer.json").read_text())
    assert src["models"] == z["models"] and src["inputs"] == z["inputs"]


@pytest.mark.parametrize(
    "field",
    [
        "runtime",
        "placement",
        "calibration",
        "attribution",
        "vocabulary",
        "unseen",
        "selection",
        "exam",
        "prefix_study",
    ],
)
def test_disallow_confounds(field):
    z = profile()
    z[field] = {}
    with pytest.raises(ValueError):
        validate_suite(z)


@pytest.mark.parametrize(
    "field",
    ["compression", "digest", "mismatch", "layout", "threshold", "count", "parent", "repeat"],
)
def test_tampering(field):
    z = profile()
    if field == "compression":
        z[field]["Packed"] = "shared_866"
    elif field == "digest":
        z["frozen"]["receipt"]["core_sha256"] = "short"
    elif field == "mismatch":
        z["models"]["Packed"]["training.pt"] = "0" * 64
    elif field == "layout":
        z["decode_plan"]["layout"][0]["selected"] = "legacy"
    elif field == "threshold":
        z["acceleration"]["tolerance"] = 0.03
    elif field == "count":
        z["active_groups"].pop()
    elif field == "parent":
        z["frozen"]["origin"] = 51
    else:
        z["models"]["Repeat"] = None
    with pytest.raises(ValueError):
        validate_suite(z)
