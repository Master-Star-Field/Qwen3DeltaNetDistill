import sys
import json
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import pytest
from occ_distill.evaluation import attribution as a
from occ_distill.evaluation import matched_final as w
from occ_distill.evaluation import runtime_trial as rt
from occ_distill.evaluation import full_w6_export as w6
from occ_distill.evaluation import transfer_suite

P = Path("configs/distillation")


def plan(n=48):
    cfg = json.loads((P / "cache_trial.json").read_text())
    if n in (58, 60):
        frozen = cfg["frozen"]
        sig = dict(raw_sha256="1" * 64, weights_sha256="2" * 64, plan_sha256=w6.PLAN)
        cfg["frozen"] = dict(
            origin=58, config_sha256="3" * 64, receipt=w6.combined(frozen["receipt"], sig)
        )
    cache = {48: "prefix_arena", 46: "prefix", 57: "batched", 60: "prefix_arena"}.get(n, "native")
    decision = dict(sha256="7" * 64, candidate=n, cache=cache)
    cfg.update(runtime=w.design(decision, cfg["frozen"]), compression=w.COMPRESS.copy())
    return cfg


def basis(folder):
    src = folder / "annekov_sid_noise_test_53" / "runs"
    src.mkdir(parents=True)
    file = src / "probe-config.json"
    file.write_bytes((P / "w8_attribution.json").read_bytes().replace(b"\r\n", b"\n"))
    return file


@pytest.mark.parametrize("n", [44, 46, 48, 57, 58, 60])
def test_raw_basis_no_answers(tmp_path, n, monkeypatch):
    cfg = plan(n)
    path = basis(tmp_path)
    assert transfer_suite.validate(cfg) == {}
    ref = w.basis(cfg, tmp_path)
    assert "attribution" in ref
    assert list(path.parent.iterdir()) == [path]
    assert [rt.mode(cfg, label) for label in w.ARMS] == ["native"] + [cfg["runtime"]["cache"]] * 3
    monkeypatch.setattr(rt.frozen_student, "source_profile", lambda *_: None)
    group = tmp_path / "trained"
    monkeypatch.setattr(rt, "identities", lambda *_: dict(Loop=group))
    assert transfer_suite.study_identities(cfg, tmp_path) == dict(
        OCC=None, Loop=group, Tuned=None, Packed=group
    )
    path.write_bytes(b"{}")
    with pytest.raises(ValueError):
        transfer_suite.study_identities(cfg, tmp_path)


def test_runtime_tamper(tmp_path):
    basis(tmp_path)
    cfg = plan(60)
    for k in ("calibration", "selection", "unseen", "attribution", "vocabulary"):
        with pytest.raises(ValueError):
            w.validate(dict(cfg, **{k: {}}))
    for k in cfg["runtime"]:
        f = deepcopy(cfg)
        f["runtime"][k] = "bad" if k != "matched" else dict(f["runtime"][k], sha256="x")
        with pytest.raises(ValueError):
            w.validate(f)
    for k in ("manifest_sha256", "teacher_index_sha256", "inputs"):
        with pytest.raises(ValueError):
            w.basis(dict(cfg, **{k: None}), tmp_path)
    with pytest.raises(ValueError):
        w.validate(dict(cfg, models=dict(cfg["models"], Tuned=cfg["models"]["Loop"])))
    with pytest.raises(ValueError):
        w.validate(dict(cfg, compression=rt.COMPRESS))
    for k in ("offsets", "baseline", "table_sha256"):
        f = deepcopy(cfg)
        w.parent_receipt(f)[k] = "f" * 64
        with pytest.raises(ValueError):
            w.basis(f, tmp_path)


@pytest.mark.parametrize("n", [44, 48, 57, 60])
def test_initial_no_learned_parameters(n, monkeypatch, tmp_path):
    cfg = plan(n)
    fresh = Mock()
    monkeypatch.setitem(sys.modules, "occ_distill.evaluation.engine", SimpleNamespace(Engine=fresh))
    monkeypatch.setitem(
        sys.modules, "occ_distill.evaluation.prefix_engine", SimpleNamespace(PrefixEngine=fresh)
    )
    for label in w.ARMS:
        folder = None if label in ("OCC", "Tuned") else tmp_path / "selection"
        rt.engine(cfg, label, tmp_path, folder)
        kw = fresh.call_args.kwargs
        assert kw.get("checkpoint") == (folder if label == "Packed" else None)
        assert kw.get("teacher", label != "Packed") == (label != "Packed")
        if label == "OCC":
            assert kw == {}
        elif n in (48, 60):
            assert kw["fixed_workspace"] is True
        elif n == 57:
            assert kw["prefill_layout"] == "batched"
    with pytest.raises(ValueError):
        rt.engine(cfg, "Loop", tmp_path, None)


def sample(cfg, label):
    parent = w.parent_receipt(cfg)
    size = a.SIZES[w.CONTROL[label]]
    stamp = (
        dict(
            core_sha256=w.INITIAL,
            offsets_sha256=parent["offsets"],
            layout=parent["layout"],
            before=w.f.BEFORE,
            after=size,
            saved=w.f.BEFORE - size,
            treatment="compiled_int8",
        )
        if label == "Loop"
        else dict(matrices=144, checks=432, max_error=0.00026, sha256=w.COMMON, common=True)
    )
    return dict(treatment="w8_" + w.CONTROL[label], after=size, receipt=stamp)


@pytest.mark.parametrize("n", [44, 48, 57, 58, 60])
@pytest.mark.parametrize("label", ["Loop", "Tuned"])
def test_check_full_signature(n, label, monkeypatch, tmp_path):
    cfg = plan(n)
    raw = sample(cfg, label)
    receipt = cfg["frozen"]["receipt"]
    sig = receipt.get("full_w6")
    size = receipt["after"] - (32 if label == "Tuned" else 0)
    expected = w.record(cfg, label, raw, w.WORD, sig, size)
    assert expected["after"] == size
    for k in raw["receipt"]:
        bad = deepcopy(raw)
        bad["receipt"][k] = float("nan")
        with pytest.raises(ValueError):
            w.record(cfg, label, bad, w.WORD, sig, size)
    for args in [(w.WORD, sig, size + 32), ("0" * 64, sig, size), (w.WORD, {}, size)]:
        with pytest.raises(ValueError):
            w.record(cfg, label, raw, *args)
    basis(tmp_path)
    monkeypatch.setattr(w, "ROOT", tmp_path / "current")
    monkeypatch.setattr(a, "apply", lambda _m, _r, key: raw if key == w.CONTROL[label] else {})
    monkeypatch.setattr(w, "FrozenVocabulary", lambda _x, fused: Mock() if fused else None)
    monkeypatch.setattr(w, "tensor_hash", lambda _: w.WORD)
    monkeypatch.setattr(w6, "install", lambda _, verify: (sig, []))
    monkeypatch.setattr(w, "memory", lambda _: size)
    model = Mock()
    assert rt.apply(model, cfg, label) == expected
    assert rt.apply(model, cfg, label, expected) == expected
    with pytest.raises(ValueError):
        rt.apply(model, cfg, label, dict(expected, after=1))
