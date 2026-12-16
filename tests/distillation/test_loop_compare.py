"""Regression checks on synthetic weights, without touching deployment artifacts."""

import json
from pathlib import Path

import pytest
from occ_distill.evaluation import loop_compare as pair

import torch
from torch import nn


def model():
    m = nn.Module()
    m.layers = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(16)])
    for i in range(0, 16, 2):
        m.layers[i].input_mix = nn.Parameter(torch.tensor([-1.43e-4, 2.1e-4], dtype=torch.bfloat16))
    return m.to("cuda" if torch.cuda.is_available() else "cpu")


def test_frozen_contract():
    cfg = json.loads(Path("configs/distillation/return_path.json").read_text())
    assert pair.validate(cfg) == json.loads(
        Path("configs/distillation/package_transfer.json").read_text()
    )
    for override in (
        dict(arms=["Loop", "Packed"]),
        dict(groups=[6]),
        dict(method="unregistered"),
        dict(graph=1),
    ):
        with pytest.raises(ValueError):
            pair.validate(dict(cfg, trial={**cfg["trial"], **override}))
    with pytest.raises(ValueError):
        pair.validate(dict(cfg, deployment="a" * 64))


def test_just_sixteen_coefficients():
    m = model()
    original = {k: v.detach().clone() for k, v in m.named_parameters()}
    a = pair.inputs(m, disable=False)
    assert all(torch.equal(original[k], v) for k, v in m.named_parameters())
    b = pair.inputs(m, disable=True)
    assert a["other_sha256"] == b["other_sha256"] and a["original"] == b["original"]
    assert len(b["effective"]) == 8
    assert all(v == [0.0, 0.0] for v in b["effective"].values())
    assert sum(int((v != original[k]).sum()) for k, v in m.named_parameters()) == 16
    with pytest.raises(ValueError):
        pair.inputs(m, disable=True)


def test_reject_nan_or_unexpected_layers():
    m = model()
    with torch.no_grad():
        m.layers[0].input_mix[1] = float("nan")
    with pytest.raises(ValueError):
        pair.inputs(m, disable=False)
    del m.layers[0].input_mix
    with pytest.raises(ValueError):
        pair.inputs(m, disable=True)


def test_native_runtime_for_both_arms(monkeypatch):
    from types import SimpleNamespace

    m = model()
    called = []

    def engine(role, *_):
        called.append(role)
        return SimpleNamespace(model=m), pair.WEIGHTS

    monkeypatch.setattr(pair.batch_delivery, "load_engine", engine)
    monkeypatch.setattr(pair.batch_delivery, "check_modules", lambda e, label: None)
    monkeypatch.setattr(pair, "memory", lambda m: 64)
    for label in ("Loop", "Packed"):
        _, rec, stats = pair.load(
            label, None, {"frozen": {"receipt": {"after": 64}}}, None, pair.PLANS["off"], None
        )
        assert stats is None and rec["mix"]["disabled"] == (label == "Packed")
    assert called == ["Packed", "Packed"]
