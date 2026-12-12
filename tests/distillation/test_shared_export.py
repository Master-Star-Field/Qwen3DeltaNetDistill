import json
from copy import deepcopy
from pathlib import Path

import pytest
from occ_distill.evaluation.shared_export import SAVED, DESIGN, TARGET, validate_shared
from occ_distill.evaluation.transfer_suite import validate, export_model
from occ_distill.evaluation.lowbit_calibration import SPEC
from occ_distill.evaluation.lowbit_intervention import locked

import torch


def example():
    return json.loads(Path("configs/distillation/shared_transfer.json").read_text())


def test_calibration_design_does_not_change_records():
    cfg = example()
    validate_shared(cfg)
    assert validate(cfg) == {}
    assert DESIGN == cfg["calibration"]
    assert all(v == DESIGN[k] for k, v in SPEC.items() if k != "common_bits")
    assert DESIGN["common_bits"] == 8 and DESIGN["correction_bits"] == [6, 6]
    assert SAVED == 1324482560 and TARGET == 5339830560
    data = dict(
        design=DESIGN,
        parent=cfg["models"]["Loop"]["training.pt"],
        records=[
            dict(
                ids_sha256=DESIGN["ids_sha256"][i],
                episodes=64,
                tokens=DESIGN["tokens"][i],
                moments={"x": []},
            )
            for i in [0, 1]
        ],
    )
    locked(cfg, data, ["x"], design=DESIGN)
    with pytest.raises(ValueError):
        locked(cfg, data, ["x"])
    with pytest.raises(ValueError):
        validate(dict(cfg, calibration=SPEC))
    with pytest.raises(ValueError):
        validate(dict(cfg, active_groups=[3, 4, 6, 7]))
    with pytest.raises(ValueError):
        validate(dict(cfg, compression={"Packed": "joint_lowbits"}))
    bad = deepcopy(cfg)
    for k in ("Loop", "Packed"):
        bad["models"][k]["training.pt"] = "2" * 64
    with pytest.raises(ValueError):
        validate(bad)
    with pytest.raises(ValueError):
        export_model(torch.nn.Linear(64, 64), cfg)


def test_paired_route_requires_reproducible_export(monkeypatch):
    cfg = example()
    runs = []

    def mock(model, cfg, *, details):
        runs.append(details)
        return dict(core_sha256=model, rows=[1] if details else [])

    monkeypatch.setattr("occ_distill.evaluation.shared_export.export_shared", mock)
    a = export_model("abc", cfg)
    assert export_model("abc", cfg, a)["core_sha256"] == a["core_sha256"]
    with pytest.raises(ValueError, match="mismatch"):
        export_model("def", cfg, a)
    assert runs == [True, False, False]
    script = Path("scripts/distillation/run_paired_transfer.sh").read_text()
    assert script.count("== shared_transfer") == 3
    assert (
        script.index("lowbit_calibration")
        < script.index("transfer_suite")
        < script.index("core_latency")
    )
    y = Path("cryri_runs/shared_transfer.yaml").read_text()
    assert "run_paired_transfer.sh shared_transfer" in y and "annekov_sid_noise_test_45" in y
