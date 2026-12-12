"""The eight-group export must use the exact trained parent and both train-only slices."""

import json
from pathlib import Path

import pytest
from occ_distill.evaluation.transfer_suite import validate, verify_lineage
from occ_distill.evaluation.lowbit_calibration import SPEC
from occ_distill.evaluation.lowbit_intervention import SAVED


def profile(name):
    return json.loads(Path(f"configs/distillation/{name}.json").read_text())


def test_all_groups_no_new_training_or_calibration_data():
    small = profile("lowbit_transfer")
    full = profile("lowbit_all")
    assert validate(full) == {}
    assert full["calibration"] == small["calibration"] == SPEC
    assert full["models"] == profile("compiled_all")["models"]
    assert full["active_groups"] == list(range(8))
    assert {k for k in full if full[k] != small[k]} == {"models", "active_groups"}
    assert full["models"]["Loop"] == full["models"]["Packed"]
    assert full["models"]["Loop"]["training.pt"] == (
        "5e79f84c1cf526f2e80cc98f22e0c58c491a847090de390448bb85257c5817cb"
    )
    assert 2 * SAVED == 1831731200
    assert full["compression"] == {"Packed": "joint_lowbits"}


@pytest.mark.parametrize("name", ["lowbit_transfer", "lowbit_all", "compiled_all"])
def test_profile_must_replay_coverage_and_visits(name, tmp_path):
    cfg = profile(name)
    checkpoint = tmp_path / "channel-selection.json"
    folders = {"OCC": None, "Loop": tmp_path, "Packed": tmp_path}
    active = cfg["active_groups"]
    selection = {
        "variant": "loop_delta",
        "active_groups": active,
        "schedules": {str(g): [0, 1, 2] for g in active},
    }
    checkpoint.write_text(json.dumps(selection))
    verify_lineage(cfg, folders)
    for wrong in (active[1:], active[::-1], active + [active[-1]]):
        checkpoint.write_text(json.dumps(dict(selection, active_groups=wrong)))
        with pytest.raises(ValueError, match="Coverage"):
            verify_lineage(cfg, folders)
    selection["schedules"][str(active[0])] = [0, 2]
    checkpoint.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="depth"):
        verify_lineage(cfg, folders)


def test_paired_transfer_runner_includes_calibration_and_timings():
    runner = Path("scripts/distillation/run_paired_transfer.sh").read_text()
    assert runner.count("== lowbit_all") == 3
    assert (
        runner.index("lowbit_calibration")
        < runner.index("transfer_suite")
        < runner.index("core_latency")
    )
    config = Path("cryri_runs/lowbit_all.yaml").read_text()
    assert "run_paired_transfer.sh lowbit_all" in config
    assert 'description: "annekov_sid_noise_test_43"' in config
