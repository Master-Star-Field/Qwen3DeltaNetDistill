import json
from pathlib import Path

import pytest
from occ_distill.models.loop_delta import LoopLinear
from occ_distill.models.loop_decode import configure
from occ_distill.evaluation.transfer_suite import validate, export_model
from occ_distill.evaluation.fixed_partition import validate_plan

import torch


def cfg():
    return json.loads(Path("configs/distillation/partition_transfer.json").read_text())


def test_fixed_layout_identity():
    c = cfg()
    assert validate(c) == {}
    plan = validate_plan(c["decode_plan"])
    assert len(plan) == 15
    assert plan[1, 8192, 2560, 64] == "row8"
    assert plan[8, 4096, 2560, 64] == "n32s8"
    assert plan[32, 2560, 9216, 64] == "n64s8"
    assert c["models"]["Packed"] == c["models"]["Loop"]
    assert c["compression"] == {"Packed": "partitioned_bf16"}


@pytest.mark.parametrize("case", ["shape", "missing", "signature", "declaration", "trained"])
def test_locked_layout(case):
    c = cfg()
    if case == "shape":
        c["decode_plan"]["layout"][0]["selected"] = "row1"
    if case == "missing":
        del c["decode_plan"]["layout"][-1]
    if case == "signature":
        c["decode_plan"]["profile_sha256"] = "f" * 64
    if case == "declaration":
        c["compression"]["Packed"] = "compiled_int8"
    if case == "trained":
        c["models"]["Loop"]["training.pt"] = "0" * 64
    with pytest.raises(ValueError):
        validate(c)


def test_same_export_across_processes(monkeypatch):
    def install(model, active, spec):
        return {"sha": model, "group": active, "digest": spec["digest"]}

    monkeypatch.setattr("occ_distill.evaluation.fixed_partition.install", install)
    first = export_model(1, cfg())
    assert first == export_model(1, cfg(), first)
    with pytest.raises(ValueError):
        export_model(2, cfg(), first)


def test_dispatch_scoped_to_projection_and_token(monkeypatch):
    def make():
        obj = LoopLinear(torch.nn.Linear(64, 64, bias=False), 64, trainable=False)
        obj.weight.data.fill_(1)
        obj.codes.zero_()
        obj.scales.zero_()
        return obj

    proj = make()
    native = make()
    proj.decode_batches = (1,)
    proj.decode_layout = {1: "row8"}
    calls = []

    def mock(hidden, core, codes, scales, group, name):
        calls.append(name)
        return torch.zeros_like(hidden)

    monkeypatch.setattr("occ_distill.models.loop_partition.specialized", mock)
    x = torch.ones(1, 1, 64)
    with torch.inference_mode():
        assert proj(x, depth=0).sum() > 0
        assert proj(x.expand(1, 2, 64), depth=2).sum() > 0
        assert proj(x.expand(2, 1, 64), depth=1).sum() > 0
        assert native(x, depth=2).sum() > 0
        assert proj(x, depth=1).sum() == 0
        assert proj(x, depth=2).sum() == 0
        assert calls == ["row8", "row8"]
        configure(proj)
        assert not proj.decode_batches and proj.decode_layout is None
        assert proj(x, depth=1).sum() > 0
    assert len(calls) == 2
