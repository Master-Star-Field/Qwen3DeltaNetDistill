import json
from copy import deepcopy
from pathlib import Path

import pytest
from occ_distill.models.loop_partition import layouts, permitted
from occ_distill.evaluation.transfer_suite import validate, export_model
from occ_distill.evaluation.compiled_intervention import verify_layout, validate_screen


def config():
    return json.loads(Path("configs/distillation/compiled_transfer.json").read_text())


def test_compiled_identity():
    cfg = config()
    assert validate(cfg) == {}
    assert list(cfg["models"]) == ["OCC", "Loop", "Packed"]
    assert cfg["models"]["Loop"] == cfg["models"]["Packed"]
    assert cfg["compression"] == {"Packed": "compiled_int8"}
    bad = deepcopy(cfg)
    bad["models"]["Packed"]["training.pt"] = "0" * 64
    with pytest.raises(ValueError):
        validate(bad)
    cfg["compression"]["Packed"] = "int8"
    with pytest.raises(ValueError):
        validate(cfg)


def test_weight_plan_replayed(monkeypatch):
    cfg = config()

    def mocked(model, *, active, layout):
        assert active == [3, 4, 6, 7]
        return dict(
            rows=[{}] if layout is None else [],
            screen=[],
            layout=layout or [{"a": 1}],
            digest=model,
        )

    monkeypatch.setattr("occ_distill.evaluation.compiled_intervention.compile_export", mocked)
    full = export_model("hash", cfg)
    back = export_model("hash", cfg, full)
    assert back["layout"] == full["layout"]
    with pytest.raises(ValueError):
        export_model("tampered", cfg, full)


def calibration():
    output = []
    for b in (1, 8, 32):
        key = [b, 1024, 2560, 64]
        profile = {}
        for name in ["native_first", "native_last", *layouts(b)]:
            if not name.startswith("native_") and not permitted(*key, name):
                continue
            t = 10 if name.startswith("native_") else 9.9
            profile[name] = dict(valid=True, relative_l2=0.0, samples_us=[t] * 5, us=t)
        output.append(dict(key=key, selected="native", scratch_bytes=0, profile=profile))
    return output


def test_precommit_screen():
    source = calibration()
    validate_screen(source)
    chosen = verify_layout(source, [(1024, 2560)])
    assert len(chosen) == 3 and set(chosen.values()) == {"native"}
    for rows in (source[:2], source + [source[1]]):
        with pytest.raises(ValueError):
            verify_layout(rows, [(1024, 2560)])
    source[1]["selected"] = "n32s8"
    with pytest.raises(ValueError):
        validate_screen(source)
    source[1]["profile"]["n32s8"].update(samples_us=[9.0] * 5, us=9.0)
    source[1]["scratch_bytes"] = 4 * 8 * 1024 * 8
    validate_screen(source)
    for k, v in [("samples_us", [9.4] * 5), ("valid", False), ("relative_l2", 0.01), ("us", 99)]:
        bad = deepcopy(source)
        bad[1]["profile"]["n32s8"][k] = v
        with pytest.raises(ValueError):
            validate_screen(bad)
    del source[2]["profile"]["native_last"]
    with pytest.raises(ValueError):
        validate_screen(source)
