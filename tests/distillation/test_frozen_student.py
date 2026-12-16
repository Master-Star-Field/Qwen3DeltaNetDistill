import json
from copy import deepcopy
from pathlib import Path

import pytest
from occ_distill.evaluation import (
    loader_probe,
    unseen_probe,
    vocab_export,
    transfer_suite,
    lowbit_calibration,
)
from occ_distill.evaluation import unseen_final as u
from occ_distill.evaluation import frozen_student as f
from occ_distill.runtime.io import sha256, atomic_json

PROFILES = {
    29: "compiled_all",
    43: "lowbit_all",
    44: "compiled_all",
    45: "shared_transfer",
    51: "shared_transfer",
}


def ex(name):
    return json.loads(Path("configs/distillation", name + ".json").read_text())


def setup_plan(folder, n):
    cfg = ex("unseen_probe")
    cfg.update(controls={}, selection=dict(sha256="9" * 64, candidate=n, cache="native"))
    cfg["unseen"].update(
        arm="B", tokens=59924, layout_sha256=u.FORMAT, file_sha256=u.B_SHA, source_sha256=u.SOURCE
    )
    previous = ex(PROFILES[n])
    src = folder / f"annekov_sid_noise_test_{n}" / "runs"
    src.mkdir(parents=True)
    layout = [
        dict(key=[batch, x, y, 64], selected="native")
        for x, y in sorted(f.SHAPES)
        for batch in (1, 8, 32)
    ]
    key, size = f.ORIGINS[n]
    receipt = dict(treatment=key, before=f.BEFORE, after=size)
    if n in (44, 51):
        receipt.update(
            baseline="a" * 64,
            offsets="b" * 64,
            table_sha256="c" * 64,
            before=f.CONTROL_BYTES if n == 44 else f.ORIGINS[45][1],
            layout=layout,
        )
        previous["vocabulary"] = dict(
            profile="tied_w8",
            mode="symmetric_group64",
            shape=[248320, 2560],
            tolerance=0.003,
            origin=29 if n == 44 else 45,
            groups=8,
            baseline_sha256=receipt["baseline"],
            offsets_sha256=receipt["offsets"],
            layout=layout,
        )
    else:
        receipt.update(core_sha256="a" * 64, offsets_sha256="b" * 64, saved=f.BEFORE - size)
        if n not in (45, 51):
            receipt.update(layout=layout)
    if n in (43, 45, 51):
        stats = src / "activation-stats.json"
        atomic_json(stats, {"training": "calibration-only"})
        receipt["calibration_sha256"] = sha256(stats)
    if n == 51:
        del receipt["layout"]
        del previous["vocabulary"]["layout"]
        previous["vocabulary"]["calibration_sha256"] = receipt["calibration_sha256"]
    atomic_json(src / "probe-config.json", previous)
    cfg.update(
        frozen=dict(origin=n, receipt=receipt, config_sha256=sha256(src / "probe-config.json"))
    )
    return cfg, src


@pytest.mark.parametrize("n", list(PROFILES))
def test_pin_without_scores(tmp_path, n, monkeypatch):
    cfg, src = setup_plan(tmp_path, n)
    u.preflight(cfg, tmp_path)
    assert not (src / "probe-results.json").exists()
    assert f.source_profile(cfg, tmp_path)["models"]["Loop"] == cfg["models"]["Loop"]
    out = tmp_path / "recall"
    out.mkdir()
    monkeypatch.setattr(f, "ROOT", out)
    dst = out / "activation-stats.json"
    monkeypatch.setattr(lowbit_calibration, "FILE", dst)
    expected = cfg["frozen"]["receipt"]
    seen = []

    def mock(model, profile, previous):
        seen.append(1)
        assert f.signature(previous) == expected
        assert ("screen" in previous) == (n in (29, 43))
        assert ("rows" in previous) == (n not in (44, 51))
        assert dst.exists() == (n in (43, 45, 51))
        if dst.exists():
            assert sha256(dst) == expected["calibration_sha256"]
        return previous

    monkeypatch.setattr(transfer_suite, "export_model", mock)
    monkeypatch.setattr(vocab_export, "export_vocab", lambda m, p, label, r: mock(m, p, r))
    monkeypatch.setattr(loader_probe, "memory", lambda m: expected["after"])
    assert f.replay(object(), cfg) == expected
    assert len(seen) == 1
    monkeypatch.setattr(loader_probe, "memory", lambda m: expected["after"] + 1)
    with pytest.raises(ValueError):
        f.replay(object(), cfg)
    monkeypatch.setattr(transfer_suite, "export_model", lambda *a: dict(expected, after=0))
    monkeypatch.setattr(vocab_export, "export_vocab", lambda *a: dict(expected, after=0))
    monkeypatch.setattr(loader_probe, "memory", lambda m: expected["after"])
    with pytest.raises(ValueError):
        f.replay(object(), cfg)
    if n in (43, 45, 51):
        dst.write_text("changed")
        with pytest.raises(ValueError):
            f.prepare_stats(cfg, tmp_path, dst)
        (src / "activation-stats.json").write_text("changed")
        with pytest.raises(ValueError):
            f.source_profile(cfg, tmp_path)
    (src / "probe-config.json").write_text("changed")
    with pytest.raises(ValueError):
        f.source_profile(cfg, tmp_path)


@pytest.mark.parametrize("n", list(PROFILES))
def test_unseen_arm_rejects_mixing(tmp_path, n):
    cfg, _ = setup_plan(tmp_path, n)
    with pytest.raises(ValueError):
        unseen_probe.validate(cfg)
    u.validate(cfg)
    for k, value in dict(
        arm="A",
        tokens=62264,
        labels=[33, 32, 34, 35, 36],
        batch=1,
        file_sha256=unseen_probe.INPUT_SHA,
        views=256,
    ).items():
        with pytest.raises(ValueError):
            u.validate(dict(cfg, unseen=dict(cfg["unseen"], **{k: value})))
    for k, value in dict(candidate=20, cache="unassigned", sha256="0").items():
        with pytest.raises(ValueError):
            u.validate(dict(cfg, selection=dict(cfg["selection"], **{k: value})))
    for k, value in dict(
        active_groups=[1, 3, 6, 7], seed=8, controls={"Init": "initialize"}, calibration={}
    ).items():
        with pytest.raises(ValueError):
            u.validate(dict(cfg, **{k: value}))
    for k in cfg["frozen"]["receipt"]:
        bad = deepcopy(cfg)
        del bad["frozen"]["receipt"][k]
        with pytest.raises(ValueError):
            u.validate(bad)
    if n not in (45, 51):
        bad = deepcopy(cfg)
        bad["frozen"]["receipt"]["layout"][0]["selected"] = "legacy"
        with pytest.raises(ValueError):
            u.validate(bad)


def test_wrong_profile_even_when_redigested(tmp_path):
    cfg, src = setup_plan(tmp_path, 29)
    path = src / "probe-config.json"
    altered = json.loads(path.read_text())
    altered["teacher_index_sha256"] = "c" * 64
    atomic_json(path, altered)
    cfg["frozen"]["config_sha256"] = sha256(path)
    with pytest.raises(ValueError):
        u.preflight(cfg, tmp_path)
    with pytest.raises(ValueError):
        u.validate(dict(cfg, selection=dict(cfg["selection"], candidate=46)))
    u.validate(dict(cfg, selection=dict(cfg["selection"], candidate=46, cache="prefix")))
    u.validate(dict(cfg, selection=dict(cfg["selection"], candidate=57, cache="batched")))
    with pytest.raises(ValueError):
        u.validate(dict(cfg, selection=dict(cfg["selection"], candidate=57, cache="grouped")))
    u.validate(dict(cfg, selection=dict(cfg["selection"], candidate=48, cache="prefix_arena")))
    with pytest.raises(ValueError):
        u.validate(dict(cfg, selection=dict(cfg["selection"], candidate=48, cache="prefix")))


@pytest.mark.parametrize("cache", ["prefix", "prefix_arena", "grouped", "batched"])
def test_four_arms_keep_both_teacher_controls(tmp_path, monkeypatch, cache):
    import sys
    from types import SimpleNamespace

    from occ_distill.evaluation import runtime_trial as rt

    cfg, _ = setup_plan(tmp_path, 29)
    for k in ("unseen", "selection"):
        del cfg[k]
    cfg.update(runtime=rt.design(cache), compression=rt.COMPRESS.copy())
    cfg["models"].update(Tuned=None, Packed=cfg["models"]["Loop"].copy())
    assert transfer_suite.validate(cfg) == {}
    parent = tmp_path / "proof"
    parent.mkdir()
    atomic_json(
        parent / "channel-selection.json",
        dict(
            variant="loop_delta",
            active_groups=list(range(8)),
            schedules={str(i): [0, 1, 2] for i in range(8)},
        ),
    )
    monkeypatch.setattr(rt, "identities", lambda c, s: {"OCC": None, "Loop": parent})
    paths = transfer_suite.study_identities(cfg, tmp_path)
    assert list(paths) == rt.LABELS
    assert paths == dict(OCC=None, Loop=parent, Tuned=None, Packed=parent)
    transfer_suite.verify_lineage(cfg, paths)
    for name in paths:
        bad = deepcopy(cfg)
        bad["models"][name] = {"bogus": 1} if rt.teacher(name) else None
        with pytest.raises((TypeError, KeyError, ValueError)):
            transfer_suite.validate(bad)
    # The routing contract must run even on a CPU-only host with no FLA installed.
    monkeypatch.setitem(
        sys.modules,
        "occ_distill.evaluation.engine",
        SimpleNamespace(Engine=lambda root, **kw: ("normal", kw)),
    )
    monkeypatch.setitem(
        sys.modules,
        "occ_distill.evaluation.prefix_engine",
        SimpleNamespace(PrefixEngine=lambda root, **kw: ("prefix", kw)),
    )
    monkeypatch.setattr(f, "replay", lambda obj, c: c["frozen"]["receipt"])
    for name in paths:
        family, kw = rt.engine(cfg, name, tmp_path, paths[name])
        boosted = name in ("Tuned", "Packed")
        if boosted and cache in ("prefix", "prefix_arena"):
            assert kw["fixed_workspace"] == (cache == "prefix_arena")
            assert family == "prefix" and kw["teacher"] == rt.teacher(name)
        else:
            assert family == "normal"
            assert kw.get("cache_quantum", 2048) == (
                128 if boosted and cache != "batched" else 2048
            )
            assert kw.get("prefill_layout", "standard") == (cache if boosted else "standard")
        assert kw.get("checkpoint") == paths[name]
        with pytest.raises(ValueError):
            rt.engine(cfg, name, tmp_path, parent if rt.teacher(name) else None)
        monkeypatch.setattr(rt, "memory", lambda obj: obj)
        storage = rt.WEIGHTS if rt.teacher(name) else cfg["frozen"]["receipt"]["after"]
        a = rt.apply(storage, cfg, name)
        assert a["cache"] == (cache if boosted else "native")
        assert a["receipt"] == (None if rt.teacher(name) else cfg["frozen"]["receipt"])
        assert rt.apply(storage, cfg, name, a) == a
        with pytest.raises(ValueError):
            rt.apply(storage, cfg, name, dict(a, after=1))
        with pytest.raises(ValueError):
            rt.apply(storage + 1, cfg, name)
    with pytest.raises(ValueError):
        rt.teacher("Other")
    with pytest.raises(ValueError):
        rt.design("other")
    with pytest.raises(ValueError):
        transfer_suite.validate(dict(cfg, controls={"Init": "initialize"}))
    with pytest.raises(ValueError):
        transfer_suite.validate(dict(cfg, calibration={}))
    with pytest.raises(ValueError):
        transfer_suite.validate(dict(cfg, runtime=rt.design("grouped") | {"tail": "int8"}))
    with pytest.raises(ValueError):
        transfer_suite.validate(dict(cfg, compression={"Packed": "shared_866"}))
    del cfg["runtime"]
    with pytest.raises(ValueError):
        transfer_suite.validate(cfg)


def test_timing_shapes_kept():
    from occ_distill.evaluation.core_latency import plan

    rows = list(plan(list(range(65000))))
    assert len(rows) == 14
    assert all(
        len(prompts) == b and all(len(p) == width for p in prompts)
        for width, b, prompts, n, r in rows
    )
    assert all((n, r) == (256, 3) for _, _, _, n, r in rows[:12])
    assert [width for width, _, _, n, r in rows if (n, r) == (2048, 1)] == [4096, 32768]


def test_shared_vocab_frozen_rebuild(tmp_path, monkeypatch):
    from occ_distill.runtime import paths
    from occ_distill.evaluation import shared_export

    plan, folder = setup_plan(tmp_path, 51)
    expected = plan["frozen"]["receipt"]
    cfg = json.loads((folder / "probe-config.json").read_text())
    parent = tmp_path / "annekov_sid_noise_test_45" / "runs"
    parent.mkdir(parents=True)
    stats = parent / "activation-stats.json"
    stats.write_bytes((folder / "activation-stats.json").read_bytes())
    output = tmp_path / "new"
    output.mkdir()
    out = output / "activation-stats.json"
    monkeypatch.setattr(paths, "ROOT", output)
    monkeypatch.setattr(shared_export, "FILE", out)

    def base(model, cfg, details):
        shared_export.validate_shared(cfg)
        assert not details
        return dict(
            after=vocab_export.SHARED_BYTES,
            core_sha256=expected["baseline"],
            offsets_sha256=expected["offsets"],
            calibration_sha256=sha256(out),
        )

    monkeypatch.setattr(shared_export, "export_shared", base)
    proof = vocab_export.export_vocab(object(), cfg, "Loop")
    assert proof["treatment"] == "shared_control"
    assert out.read_bytes() == stats.read_bytes()
    assert proof["before"] == proof["after"] == expected["before"]
    assert transfer_suite.validate(cfg) == {}
    for k, value in dict(
        baseline_sha256="b" * 64,
        offsets_sha256="e" * 64,
        origin=29,
        layout=[],
        calibration_sha256="d" * 64,
    ).items():
        altered = deepcopy(cfg)
        altered["vocabulary"][k] = value
        with pytest.raises(ValueError):
            vocab_export.export_vocab(object(), altered, "Loop")
    with pytest.raises(ValueError):
        vocab_export.export_vocab(object(), cfg, "Loop", dict(proof, after=1))
    out.write_bytes(b"changed")
    with pytest.raises(ValueError):
        vocab_export.export_vocab(object(), cfg, "Loop")


@pytest.mark.parametrize("n", list(PROFILES))
def test_package_ruler_requires_verified_choice(n, tmp_path):
    from occ_distill.evaluation import package_io as io
    from occ_distill.evaluation import package_transfer as deployment

    cfg, _ = setup_plan(tmp_path, n)
    del cfg["unseen"]
    cfg["ruler_extension"] = ex("ruler_extension")["ruler_extension"]
    meta = dict(
        version=io.FORMAT,
        parent=io.PARENT,
        base=io.CONFIG,
        frozen=cfg["frozen"],
        cache="native",
        prefill=256,
        selection=cfg["selection"]["sha256"],
        vocab=dict(size=248320, eos=24, pad=25),
        count=123,
        total_bytes=f.ORIGINS[n][1],
        tensor_sha256="7" * 64,
        files={
            "tokenizer.json": io.TOKENIZER,
            "text-config.json": "3" * 64,
            "model.safetensors": "8" * 64,
        },
    )
    folder = tmp_path / "annekov_sid_noise_test_50" / "deployment"
    folder.mkdir(parents=True)
    file = folder / "manifest.json"
    atomic_json(file, meta)
    cfg["deployment"] = sha256(file)
    ready = folder / "READY"
    ready.write_text(cfg["deployment"] + "\n", encoding="ascii")
    assert deployment.pending(cfg, tmp_path) == folder
    for invalid in [True, 71.0, 72, -1, "71", 71]:
        with pytest.raises(ValueError):
            deployment.pending(cfg, tmp_path, source=invalid)
    if n == 44:
        extra = tmp_path / "annekov_sid_noise_test_71" / "deployment"
        extra.mkdir(parents=True)
        other = deepcopy(cfg)
        other["selection"].update(candidate=48, cache="prefix_arena", sha256="e" * 64)
        atomic_json(extra / "manifest.json", dict(meta, cache="prefix_arena", selection="e" * 64))
        other["deployment"] = sha256(extra / "manifest.json")
        (extra / "READY").write_text(other["deployment"] + "\n", encoding="ascii")
        assert deployment.pending(other, tmp_path, source=71) == extra
        with pytest.raises(ValueError):
            deployment.pending(other, tmp_path)
        with pytest.raises(ValueError):
            deployment.pending(dict(other, deployment=cfg["deployment"]), tmp_path, source=71)
    for change in (
        dict(selection="0" * 64),
        dict(cache="grouped"),
        dict(total_bytes=123),
        dict(parent="b" * 64),
        dict(frozen=dict(cfg["frozen"], origin=-3)),
    ):
        with pytest.raises(ValueError):
            deployment.match(cfg, dict(meta, **change))
    for k, v in (("batch", 2), ("input_file", "2" * 64), ("extension", {}), ("answer_budget", 1)):
        with pytest.raises(ValueError):
            deployment.validate(dict(cfg, ruler_extension=dict(cfg["ruler_extension"], **{k: v})))
    ready.write_text("0" * 64 + "\n")
    with pytest.raises(ValueError):
        deployment.pending(cfg, tmp_path)
    ready.write_text(cfg["deployment"] + "\n")
    file.write_text("{}")
    with pytest.raises(ValueError):
        deployment.pending(cfg, tmp_path)


def test_runtime_records_unfiltered_tokens_only(tmp_path, monkeypatch):
    from occ_distill.runtime import paths
    from occ_distill.evaluation import runtime_trial as rt

    monkeypatch.setattr(paths, "ROOT", tmp_path)
    (tmp_path / "runs").mkdir()

    class Engine:
        def generate(self, prompts, max_new, pad_id, eos_ids):
            return [[2], [7, 8]]

    engine = Engine()

    def run(engine, tokenizer, label):
        x = engine.generate([[2, 1, 1], [9]], 2, 0, {2})
        assert x == [[2], [7, 8]]
        x[0].clear()

    rt.record_generation(engine, run, None, "Loop", "tiny")
    values = json.loads((tmp_path / "runs/transfer-replay-Loop-tiny.json").read_text())
    assert [r["tokens"] for r in values] == [[2], [7, 8]]
    assert [r["eos"] for r in values] == [True, False]
    assert [r["prompt_tokens"] for r in values] == [3, 1]
    assert "generate" not in vars(engine)

    def fail(*args):
        raise RuntimeError("abort")

    with pytest.raises(RuntimeError):
        rt.record_generation(engine, fail, None, "Loop", "ruler")
    assert "generate" not in vars(engine)
    assert not (tmp_path / "runs/transfer-replay-Loop-ruler.json").exists()


def _six_cfg(tmp_path):
    from occ_distill.evaluation import runtime_trial as rt
    from occ_distill.evaluation import full_w6_export as w

    cfg, _ = setup_plan(tmp_path, 44)
    layer = cfg["models"]["Loop"]
    trial = ex("compiled_all")
    trial.update(
        frozen=deepcopy(cfg["frozen"]),
        runtime=rt.weight_design(),
        compression=dict(rt.COMPRESS),
        models=dict(OCC=None, Loop=layer, Tuned=None, Packed=layer),
    )
    root = tmp_path / "annekov_sid_noise_test_58" / "runs"
    root.mkdir(parents=True)
    file = root / "probe-config.json"
    atomic_json(file, trial)
    sig = dict(raw_sha256="7" * 64, weights_sha256="8" * 64, plan_sha256=w.PLAN)
    receipt = w.combined(trial["frozen"]["receipt"], sig)
    cfg.update(frozen=dict(origin=58, config_sha256=sha256(file), receipt=receipt))
    cfg["selection"]["candidate"] = 58
    return cfg, trial, sig


def test_six_locks(tmp_path, monkeypatch):
    from occ_distill.evaluation import runtime_trial as rt
    from occ_distill.evaluation import full_w6_export as w

    cfg, trial, sig = _six_cfg(tmp_path)
    u.preflight(cfg, tmp_path)
    assert f.source_profile(cfg, tmp_path) == trial
    assert transfer_suite.validate(trial) == {}
    assert all(rt.mode(trial, m) == "native" for m in trial["models"])
    assert w.AFTER == 4070603040
    assert f.ORIGINS[58] == (w.NAME, w.AFTER)
    for name, value in (
        ("saved", 0),
        ("after", w.AFTER + 1),
        ("before", 0),
        ("treatment", "other"),
        ("parent", {"treatment": "empty"}),
        ("full_w6", dict(sig, plan_sha256="2" * 64)),
        ("full_w6", dict(sig, raw_sha256=None)),
        ("full_w6", dict(sig, extra=1)),
    ):
        bad = deepcopy(cfg)
        bad["frozen"]["receipt"][name] = value
        with pytest.raises(ValueError):
            f.validate_parent(bad)
    for field, value in (
        ("cache", "grouped"),
        ("quantum", 128),
        ("layout", "batched"),
        ("full_w6", {}),
    ):
        bad = deepcopy(trial)
        bad["runtime"][field] = value
        with pytest.raises(ValueError):
            transfer_suite.validate(bad)
    bad = deepcopy(trial)
    bad["frozen"] = cfg["frozen"]
    with pytest.raises(ValueError):
        rt.validate(bad)
    monkeypatch.setattr(f, "ROOT", tmp_path / "runs")
    actual = []

    def mock(model, prof, label, receipt):
        actual.append(receipt)
        return receipt

    monkeypatch.setattr(vocab_export, "export_vocab", mock)
    monkeypatch.setattr(w, "install", lambda m, verify: (sig, []))
    sizes = iter([f.ORIGINS[44][1], w.AFTER])
    monkeypatch.setattr(loader_probe, "memory", lambda m: next(sizes))
    assert f.replay(object(), cfg) == cfg["frozen"]["receipt"]
    assert actual == [trial["frozen"]["receipt"]]
    monkeypatch.setattr(w, "install", lambda m, verify: (dict(sig, weights_sha256="9" * 64), []))
    monkeypatch.setattr(loader_probe, "memory", lambda m: f.ORIGINS[44][1])
    with pytest.raises(ValueError):
        f.replay(object(), cfg)


def test_joint_six_placement(tmp_path, monkeypatch):
    from occ_distill.evaluation import package_probe
    from occ_distill.evaluation import runtime_trial as rt

    cfg, trial, sig = _six_cfg(tmp_path)
    cfg["selection"].update(candidate=60, cache="prefix_arena")
    u.preflight(cfg, tmp_path)
    without_questions = {k: v for k, v in cfg.items() if k != "unseen"}
    package_probe.validate(without_questions)
    trial.update(frozen=cfg["frozen"], runtime=rt.design("prefix_arena"))
    assert f.source_profile(trial, tmp_path)["runtime"] == rt.weight_design()
    assert transfer_suite.validate(trial) == {}
    for mode in ("native", "grouped", "prefix", "batched"):
        bad = deepcopy(cfg)
        bad["selection"]["cache"] = mode
        with pytest.raises(ValueError):
            u.validate(bad)
        with pytest.raises(ValueError):
            package_probe.validate({k: v for k, v in bad.items() if k != "unseen"})
        with pytest.raises(ValueError):
            rt.validate(
                dict(trial, runtime=rt.weight_design() if mode == "native" else rt.design(mode))
            )
    for n in (46, 48, 49, 57, 58, 60.0):
        assert not f.selected_runtime(cfg["frozen"], dict(candidate=n, cache="prefix_arena"))
    parent = f.source_profile(trial, tmp_path)["frozen"]
    assert not f.selected_runtime(parent, cfg["selection"])
    assert not f.selected_runtime(parent, dict(candidate=60, cache="native"))
    assert f.selected_runtime(parent, dict(candidate=48, cache="prefix_arena"))
    monkeypatch.setattr(f, "replay", lambda m, c: c["frozen"]["receipt"])
    for name in rt.LABELS:
        size = rt.WEIGHTS if rt.teacher(name) else f.ORIGINS[58][1]
        monkeypatch.setattr(rt, "memory", lambda m, size=size: size)
        result = rt.apply(None, trial, name)
        assert result["cache"] == ("prefix_arena" if name in ("Tuned", "Packed") else "native")
        assert result["after"] == size and "checks" not in result
        assert result == rt.apply(None, trial, name, result)
        with pytest.raises(ValueError):
            rt.apply(None, trial, name, dict(result, cache="grouped"))


def test_six_timing_replay(tmp_path, monkeypatch):
    from occ_distill.evaluation import runtime_trial as rt
    from occ_distill.evaluation import full_w6_export as w

    _, trial, sig = _six_cfg(tmp_path)
    monkeypatch.setattr(f, "replay", lambda m, c: c["frozen"]["receipt"])
    monkeypatch.setattr(w, "install", lambda m, verify: (sig, [1] * 56 if verify else []))
    for label in rt.LABELS:
        size = rt.WEIGHTS if rt.teacher(label) else f.ORIGINS[44][1]
        monkeypatch.setattr(rt, "memory", lambda m, size=size: size)
        treatment = rt.apply(None, trial, label)
        expected = label in ("Tuned", "Packed")
        assert ("checks" in treatment) == expected
        assert treatment["after"] == size - (w.q.SAVED if expected else 0)
        assert treatment == rt.apply(None, trial, label, treatment)
        with pytest.raises(ValueError):
            rt.apply(None, trial, label, dict(treatment, after=1))
        if expected:
            for field, value in (("checks", [1] * 55), ("full_w6", dict(sig, raw_sha256="1" * 64))):
                with pytest.raises(ValueError):
                    rt.apply(None, trial, label, dict(treatment, **{field: value}))


def test_selected_batched_deployment_identity(tmp_path):
    from occ_distill.evaluation import batch_delivery as db

    cfg, _ = setup_plan(tmp_path, 44)
    del cfg["unseen"]
    cfg.update(
        ruler_extension=ex("ruler_extension")["ruler_extension"],
        deployment="4" * 64,
        selection=dict(candidate=57, cache="batched", sha256=db.PIN),
    )
    assert db.profile(dict(cfg, repeat_batch=10)) == cfg
    for changes in (
        dict(repeat_batch=True),
        dict(repeat_batch=5),
        dict(repeat_batch=10.0),
        dict(deployment="a"),
        dict(selection=dict(cfg["selection"], cache="native")),
        dict(selection=dict(cfg["selection"], sha256="9" * 64)),
        dict(ruler_extension=dict(cfg["ruler_extension"], batch=10)),
    ):
        bad = dict(cfg, repeat_batch=10)
        bad.update(changes)
        with pytest.raises(ValueError):
            db.profile(bad)
