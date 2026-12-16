import json
import runpy
from pathlib import Path

import pytest
from occ_distill.evaluation.transfer_suite import validate, verify_lineage


def make_study():
    base = {
        "training.pt": "b" * 64,
        "folder": "annekov_sid_noise_test_5/checkpoints/candidate-256",
        "channel-selection.json": "1" * 64,
    }
    other = base | {"training.pt": "e" * 64, "folder": "annekov_sid_noise_test_9/checkpoints/grpo"}
    return dict(
        models={"OCC": None, "Init": base, "Loop": base, "RLL": other},
        controls={"Init": "initialize"},
        active_groups=[3, 4, 6, 7],
        seed=2926,
        inputs={"loop-guarded-" + v * 12: v * 64 for v in "ac"},
    )


def test_paired_arms_fail_closed(tmp_path):
    study = make_study()
    assert validate(study) == study["controls"]
    for bad in (
        dict(seed=21),
        dict(controls={}),
        dict(inputs={}),
        dict(active_groups=[1, 2, 3, 4]),
        dict(models=study["models"] | {"other": None}),
        dict(models=study["models"] | {"RLL": study["models"]["Loop"]}),
        dict(models=study["models"] | {"RLL": study["models"]["RLL"] | {"folder": "../weights"}}),
    ):
        with pytest.raises(ValueError):
            validate(study | bad)
    selection = dict(variant="loop_delta", schedules={str(i): [0, 1, 2] for i in [3, 4, 6, 7]})
    (tmp_path / "channel-selection.json").write_text(json.dumps(selection))
    expected = dict(
        parent_sha256="b" * 64,
        training_sha256="e" * 64,
        changed_bfloat16={"p": 1},
        updates=1,
        step=64,
    )
    folders = {name: tmp_path for name in study["models"]}
    for changes in (
        {},
        dict(parent_sha256="a" * 64),
        dict(updates=0),
        dict(step=63),
        dict(changed_bfloat16={"p": 0}),
    ):
        (tmp_path / "manifest.json").write_text(json.dumps(expected | changes))
        if not changes:
            verify_lineage(study, folders)
        else:
            with pytest.raises(ValueError, match="Invalid parent"):
                verify_lineage(study, folders)


def test_secondary_contrasts_do_not_change_primary_gate(tmp_path):
    gate = runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "scripts/distillation/wrr_quality_gate.py")
    )
    evaluate = gate["evaluate"]
    ns = evaluate.__globals__
    ns["BENCHMARKS"] = {"tinyArc": 2}
    ns["paired_interval"] = lambda ids, d, clustered: (min(d), max(d))
    names = ["OCC", "Init", "Loop", "RLL"]
    for n, name in enumerate(names):
        (tmp_path / name).mkdir()
        rows = [
            dict(id=i, score=v, details={"prompt_hash": str(i)})
            for i, v in enumerate([1.0, 1 - 0.1 * n])
        ]
        value = dict(records=rows, model=name, suite="tinyArc", score=1 - 0.05 * n)
        path = tmp_path / name / "tinyArc.json"
        path.write_text(json.dumps(value))
    result = gate["contrasts"](tmp_path, names)
    assert result["OCC-Loop"][0]["passed"]
    assert not result["OCC-RLL"][0]["passed"]
    assert result["Loop-RLL"][0]["delta_pp"] == pytest.approx(-5)
    assert "passed" not in result["Loop-RLL"][0]
    rows[0]["details"]["prompt_hash"] = "tampered"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="different episodes"):
        gate["contrasts"](tmp_path, names)


def test_packed_contrasts_require_the_same_parent_and_preserve_controls(tmp_path):
    a = make_study()
    b = a["models"]["Loop"]
    s = a | {
        "models": dict(OCC=None, Loop=b, Packed=b),
        "controls": {},
        "compression": {"Packed": "int8_shared"},
    }
    assert validate(s) == {}
    p = {k: tmp_path for k in s["models"]}
    (tmp_path / "channel-selection.json").write_text(
        json.dumps(
            dict(
                variant="loop_delta",
                active_groups=s["active_groups"],
                schedules={str(i): [0, 1, 2] for i in s["active_groups"]},
            )
        )
    )
    verify_lineage(s, p)
    with pytest.raises(ValueError):
        verify_lineage(s, p | {"Packed": tmp_path / "other"})
    assert validate(s | {"models": s["models"] | {"RLP": a["models"]["RLL"]}}) == {}
    with pytest.raises(ValueError):
        validate(s | {"models": s["models"] | {"Packed": a["models"]["RLL"]}})
    with pytest.raises(ValueError):
        validate(s | {"compression": {}})
    with pytest.raises(ValueError):
        validate(a | {"compression": s["compression"]})
