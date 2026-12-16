"""Verify the exact subset estimators without model data or external services."""

import itertools
from random import Random
from statistics import mean
from collections import Counter

import pytest
from occ_distill.training import group_probe as gp
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.training.group_values import (
    ALL,
    GROUPS,
    DOMAINS,
    choose,
    members,
    decision,
    apply_mask,
    calibration,
    contributions,
)


def test_replacement_does_not_mutate_original():
    layers = [[object()] for _ in GROUPS]
    assert apply_mask(layers, ALL) == layers
    assert apply_mask(layers, 0) == [[] for _ in GROUPS]
    sample = apply_mask(layers, 0b00010001)
    assert sample[0][0] is layers[0][0]
    assert sample[4][0] is layers[4][0]
    sample[4].clear()
    assert len(layers[4]) == 1
    with pytest.raises(ValueError):
        apply_mask(layers[:-1], ALL)
    with pytest.raises(ValueError):
        apply_mask([[], *layers[1:]], ALL)
    for i in [True, 2.1, 256, -1]:
        with pytest.raises(ValueError):
            members(i)


def test_values_identify_cancelling_interactions():
    def model(s):
        return 2 + sum(i * 0.1 for i in members(s)) + 0.6 * (s & 5 == 5) - 1.2 * (s & 129 == 129)

    v = {i: model(i) for i in range(256)}
    result = contributions(v)
    for i, r in enumerate(result["contributions"]):
        expected = i * 0.1 + (0.3 if i in (0, 2) else 0) - (0.6 if i in (0, 7) else 0)
        assert r["phi"] == pytest.approx(expected)
    for row in result["interactions"]:
        term = {(0, 2): 0.6, (0, 7): -1.2}.get((row["left"], row["right"]), 0)
        assert row["interaction"] == pytest.approx(term)
    assert result["contributions"][0]["isolated"] == pytest.approx(0)


def test_shapley_against_all_orders():
    r = Random(123)
    f = [r.random() for _ in range(256)]
    expected = [0] * 8
    for order in itertools.permutations(GROUPS):
        mask = 0
        for g in order:
            new = mask | (1 << g)
            expected[g] += f[new] - f[mask]
            mask = new
    a = contributions(dict(enumerate(f)))["contributions"]
    assert [row["phi"] for row in a] == pytest.approx([v / 40320 for v in expected])


def test_incomplete_or_nonfinite():
    costs = {i: float(i) for i in range(256)}
    for fn in choose, contributions:
        with pytest.raises(ValueError):
            fn(dict(costs, missing=0))
        with pytest.raises(ValueError):
            fn({**costs, 21: float("inf")})


def test_heldout_limits_and_ties():
    names = choose({i: 0 for i in range(256)})
    assert names["best5"] == 31
    assert names["best8"] == 255
    assert names["same4"] == 216
    assert names["Loop"] is None
    d = {k: dict(kl=0, ce=0, hidden_nmse=0) for k in names}
    assert decision(d)["proposal"] == 8
    d["best8"]["kl"] = 0.00501
    d["best7"]["ce"] = 0.0100001
    d["best6"]["kl"] = 0.005
    d["best6"]["ce"] = 0.01
    assert decision(d)["proposal"] == 6
    d["best6"]["ce"] = 0.2
    d["best5"]["ce"] = 0.3
    assert decision(d)["proposal"] is None
    d["best8"]["kl"] = float("nan")
    with pytest.raises(ValueError):
        decision(d)


def test_calibration_has_no_duplicate_fragments():
    train = [
        dict(
            ids=[i] * 565,
            assistant=[False] * 565,
            record_id=f"t{i}",
            recovery_domain=DOMAINS[i % 8],
        )
        for i in range(256)
    ]
    dev = [dict(ids=[i] * 800, record_id=f"v{i}") for i in range(34)]
    a, p = calibration(train, dev)
    assert p["tokens"] == 512 * 32
    assert Counter(row["recovery_domain"] for row in a) == dict.fromkeys(DOMAINS, 4)
    assert len({tuple(row["ids"]) for row in a}) == 32
    assert min(row["ids"][0] for row in a) >= 34
    assert calibration(train[::-1], dev)[1] == p
    for r in train:
        if r["recovery_domain"] == "replay_1":
            r["ids"] = [0] * 565
    with pytest.raises(ValueError, match="Insufficient"):
        calibration(train, dev)


def test_recompute_fold():
    rows = [dict.fromkeys(gp.METRICS, x) for x in (1, 5, 8, 3)]
    assert gp.filtered(rows, [True, False, True, True])["ce"] == 4
    for keep in ([False] * 4, [True] * 3, [1] * 4):
        with pytest.raises(ValueError):
            gp.filtered(rows, keep)


def test_restore_contract_and_hash(tmp_path):
    folder = tmp_path / "annekov_sid_noise_test_26/checkpoints/candidate-256"
    folder.mkdir(parents=True)
    (folder / "READY").touch()
    (folder / "training.pt").write_bytes(b"fixture")
    info = dict(active_groups=list(GROUPS), schedules={str(i): [0, 1, 2] for i in GROUPS})
    atomic_json(folder / "channel-selection.json", info)
    defs = {k: sha256(folder / k) for k in ("training.pt", "channel-selection.json")}
    defs["folder"] = folder.relative_to(tmp_path).as_posix()
    c = {"subset_probe": {"sources": {"all": defs}}}
    assert gp.resolve_source(c, "all", root=tmp_path / "child") == (folder, info)
    with pytest.raises(ValueError, match="Changed source"):
        (folder / "training.pt").write_bytes(b"modified")
        gp.resolve_source(c, "all", root=tmp_path / "child")
    defs["folder"] = "../parent/elsewhere"
    with pytest.raises(ValueError, match="Invalid subset"):
        gp.resolve_source(c, "all", root=tmp_path / "child")


def test_all_264_subsets_and_confirmations(monkeypatch):
    logs = []
    groups = [[i] for i in GROUPS]

    def trial(_t, g, data, _cfg):
        n = sum(bool(x) for x in g)
        rows = [dict.fromkeys(gp.METRICS, n * i * 0.0001) for i in data]
        return dict(rows=rows, scores={k: mean(r[k] for r in rows) for k in gp.METRICS})

    monkeypatch.setattr(gp, "teacher_cache", lambda _t, records, _width, global_only: records)
    monkeypatch.setattr(gp, "assess", trial)
    monkeypatch.setattr(gp, "emit", lambda tag, step, **kwargs: logs.append(step))
    monkeypatch.setattr(gp.torch.cuda, "max_memory_allocated", lambda: 1)
    cfg = dict(
        chunk_tokens=512,
        subset_probe=dict(
            reference={
                "Loop": dict.fromkeys(gp.METRICS, 0.0008),
                "best8": dict.fromkeys(gp.METRICS, 0.0016),
            }
        ),
    )
    plan = gp.screen(None, groups, [1, 2, 3], cfg)
    assert len(plan["trials"]) == 256
    result = gp.confirm(
        None, groups, apply_mask(groups, 216), [1, 2, 3], cfg, plan["chosen"], [True, False, False]
    )
    assert result["confirmation"]["Loop"]["clean"]["ce"] == pytest.approx(0.0004)
    assert logs == list(range(1, 265))
    cfg["subset_probe"]["reference"]["Loop"]["ce"] = 1
    with pytest.raises(ValueError, match="validation drift"):
        gp.check_baseline(result["confirmation"], cfg)
