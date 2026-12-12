import json
from copy import deepcopy
from pathlib import Path

import yaml
import pytest
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.evaluation.transfer_suite import validate, verify_lineage, study_identities

ROOT = Path(__file__).resolve().parents[2]


def plan():
    return json.loads((ROOT / "configs/distillation/matched_coverage.json").read_text())


def test_launch_config_and_arms():
    a = plan()
    assert validate(a) == {"Init": "initialize"}
    assert list(a["models"]) == ["OCC", "Four", "Init", "Loop", "Repeat"]
    p = yaml.safe_load((ROOT / "cryri_runs/matched_coverage.yaml").read_text())
    assert p["cloud"]["description"] == "annekov_sid_noise_test_38"
    assert p["container"]["environment"]["COMET_MODE"] == "online"
    assert p["container"]["command"].strip().endswith("run_paired_transfer.sh matched_coverage")
    assert a["models"]["Loop"]["training.pt"].startswith("5e79f84c1cf5")
    assert a["models"]["Four"]["training.pt"].startswith("677c0f57a721")
    for key in ["placement", "controls", "active_groups"]:
        bad = deepcopy(a)
        bad[key] = {}
        with pytest.raises(ValueError):
            validate(bad)
    for name in ("Init", "Four", "Repeat"):
        bad = deepcopy(a)
        bad["models"][name] = a["models"]["Four" if name != "Four" else "Loop"]
        with pytest.raises(ValueError):
            validate(bad)


def test_loads_different_coverage_and_no_other_layers(tmp_path):
    a = plan()
    for name in ("Four", "Loop"):
        p = tmp_path / a["models"][name]["folder"]
        p.mkdir(parents=True)
        (p / "READY").touch()
        (p / "training.pt").write_text(name)
        groups = a["placement"][name]
        atomic_json(
            p / "channel-selection.json",
            dict(
                variant="loop_delta",
                active_groups=groups,
                schedules={str(i): [0, 1, 2] for i in groups},
            ),
        )
        for f in ("training.pt", "channel-selection.json"):
            a["models"][name][f] = sha256(p / f)
    a["models"]["Init"] = deepcopy(a["models"]["Loop"])
    weights = study_identities(a, tmp_path)
    assert list(weights) == list(a["models"])
    assert weights["Repeat"] is weights["OCC"] is None
    assert weights["Init"] == weights["Loop"] != weights["Four"]
    verify_lineage(a, weights)
    with pytest.raises(ValueError):
        verify_lineage(a, {**weights, "Four": weights["Loop"]})
    (weights["Four"] / "training.pt").write_bytes(b"changed")
    with pytest.raises(ValueError):
        study_identities(a, tmp_path)
