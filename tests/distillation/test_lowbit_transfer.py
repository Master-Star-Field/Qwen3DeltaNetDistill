"""Independence, completeness, and replay checks for the activation-calibrated export."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from occ_distill.models.loop_delta import LoopLinear
from occ_distill.models.loop_lowbits import ResidueProjection
from occ_distill.evaluation.transfer_suite import validate, export_model
from occ_distill.evaluation.lowbit_calibration import SPEC, collect, signature
from occ_distill.evaluation.lowbit_intervention import locked, distortion

import torch


def cfg():
    return json.loads(Path("configs/distillation/lowbit_transfer.json").read_text())


def test_calibration_pinned():
    config = cfg()
    assert validate(config) == {}
    assert config["calibration"] == SPEC
    for key in ("tokens", "ids_sha256", "common_bits", "split"):
        bad = deepcopy(config)
        bad["calibration"][key] = None
        with pytest.raises(ValueError):
            validate(bad)
    config["compression"] = {"Packed": "compiled_int8"}
    with pytest.raises(ValueError):
        validate(config)


def test_wrong_splits_and_parents():
    config = cfg()
    data = dict(
        design=SPEC,
        parent=config["models"]["Loop"]["training.pt"],
        records=[
            dict(
                ids_sha256=SPEC["ids_sha256"][i],
                tokens=SPEC["tokens"][i],
                episodes=64,
                moments={"x": []},
            )
            for i in range(2)
        ],
    )
    locked(config, data, ["x"])
    with pytest.raises(ValueError):
        locked(config, data, ["x", "y"])
    with pytest.raises(ValueError):
        locked(config, dict(data, parent="0" * 64), ["x"])
    data["records"].reverse()
    with pytest.raises(ValueError):
        locked(config, data, ["x"])


def test_calibration_export_digest_replayed(monkeypatch):
    def mocked(model, *, cfg, layout):
        return dict(
            layout=layout or [{"a": 1}],
            digest=model,
            rows=[{}] if layout is None else [],
            screen=[],
        )

    monkeypatch.setattr("occ_distill.evaluation.lowbit_intervention.export_residues", mocked)
    config = cfg()
    full = export_model("a", config)
    assert export_model("a", config, full)["layout"] == full["layout"]
    with pytest.raises(ValueError):
        export_model("b", config, full)


class Dummy:
    def __init__(self):
        torch.manual_seed(331)
        self.layer = LoopLinear(
            torch.nn.Linear(64, 4, dtype=torch.bfloat16, bias=False), 64, trainable=False
        )
        self.layer.initialize(torch.randn(3, 4, 64).bfloat16().unbind(), 1)
        self.layer.eval()
        self.layer.fused = False
        self.depths = (0, 1, 2)
        self.released = False

    def prefill(self, batch, max_new, pad_id):
        assert len(batch) == 1 and max_new == 1
        for d in self.depths:
            x = (torch.tensor(batch[0]).reshape(1, -1, 1) + d).expand(1, -1, 64)
            self.layer(x.bfloat16(), depth=d)

    def release_batch(self):
        self.released = True


def test_collect_unpadded_and_failure_releases():
    engine = Dummy()
    prompts = [[1, 4], [2, 3, 5]]
    out = collect(engine, prompts, [("x", engine.layer)])
    assert out["ids_sha256"] == signature(prompts) and out["tokens"] == 5
    assert engine.released
    assert out["moments"]["x"] == [[11.0] * 64, [18.0] * 64, [27.0] * 64]
    assert len(engine.layer._forward_pre_hooks) == 0
    for depths in ((0, 2), (0, 1, 1, 2)):
        engine.depths = depths
        engine.released = False
        with pytest.raises(ValueError):
            collect(engine, prompts, [("x", engine.layer)])
        assert engine.released and not engine.layer._forward_pre_hooks


def test_projection_audit_independent_data():
    m = Dummy().layer
    fit = torch.rand(3, 64)
    check = torch.rand(3, 64)
    obj = ResidueProjection(m, fit)
    original = distortion(m, obj, fit, check, fused=False)
    other = distortion(m, obj, fit, check * 2, fused=False)
    for name in ("joint", "uniform", "first", "absmax"):
        for i in range(3):
            a = original[name][i]["error"]
            b = other[name][i]["error"]
            assert a[:2] == b[:2] and a[2] * 2 == b[2]
