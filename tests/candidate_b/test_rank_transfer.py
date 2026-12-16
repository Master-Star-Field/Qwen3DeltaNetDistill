"""No access to Comet, SSH, external data or the GPU."""

import copy
from types import SimpleNamespace

import pytest

from occ_distill.candidate_b.artifacts import atomic, seal
from occ_distill.candidate_b.model import RANKS, WIDTH, budget, check_grid
from occ_distill.candidate_b.protocol import fingerprint, read, route_plan
from occ_distill.candidate_b.rank_probe import KEYS, anchors
from occ_distill.candidate_b.rank_transfer import (
    NAMES,
    allocate,
    paired_initialization,
    resolve,
    tile_cost,
    validation_rows,
)
from occ_distill.candidate_b.study import profiles


def scores():
    stats = {}
    for g in range(8):
        for j, key in enumerate(NAMES):
            n = tile_cost(g, j)
            stats[f"{g}.{key}"] = dict(
                bytes_if_removed=n,
                delta=dict.fromkeys(KEYS, float(g)),
                delta_answer_kl_per_MB=g * 1e6 / n,
            )
    return stats


def fixture_corpus():
    train = []
    for dom in sorted({r["domain"] for r in profiles(True)[1]["mixture"]}):
        rows = [dict(sha=f"{dom}-{i}", src=str(i), keys=[f"{dom}-{i}"], n=15) for i in range(6)]
        train.append(dict(partition="train", domain=dom, rows=rows))
    return SimpleNamespace(units=dict(train=train, dev=object(), independent=object()))


def test_same_workload_and_balanced_budget():
    first, c = profiles(rank=True)
    data, parent = profiles(True)
    assert first == data and route_plan(c) == route_plan(parent)
    assert c["rank_transfer"]["parent"] == parent["name"]
    assert c["steps"] == 8000 and c["checkpoint_interval"] == 0
    assert c["loss"] == parent["loss"] and c["name"] != parent["name"]
    assert c["rank_transfer"]["packed_bytes"] == budget()["packed"]
    grid, moves = allocate(scores())
    assert len(moves) == 12
    for g, offset in {0: -32, 2: -32, 6: 32, 7: 32, 3: 0}.items():
        assert grid[g] == [v + offset for v in RANKS]
    for i, m in enumerate(moves):
        assert tile_cost(m["donor"], i // 2) == tile_cost(m["receiver"], i // 2) == m["bytes"]
    assert allocate(dict(reversed(list(scores().items())))) == (grid, moves)
    with pytest.raises(ValueError):
        profiles(True, rank=True)


@pytest.mark.parametrize("bad", ["missing", "nan", "cost", "tied", "zero", "negative"])
def test_reject_bad_or_uninformative(bad):
    s = scores()
    k = next(iter(s))
    if bad == "missing":
        del s[k]
    if bad == "cost":
        s[k]["bytes_if_removed"] += 2
    if bad == "nan":
        s[k]["delta_answer_kl_per_MB"] = float("nan")
    if bad in {"tied", "zero", "negative"}:
        for v in s.values():
            x = {"tied": 1.0, "zero": 0.0, "negative": -v["delta"]["KL_answer"]}[bad]
            v["delta"]["KL_answer"] = x
            v["delta_answer_kl_per_MB"] = x * 1e6 / v["bytes_if_removed"]
    with pytest.raises(ValueError):
        allocate(s)


def test_malformed_grid():
    grid = [list(RANKS) for _ in range(8)]
    grid[0][1] -= WIDTH
    grid[2][1] += WIDTH
    for attempt in (grid, grid[:-1], [[32]] * 8, [[float(v) for v in RANKS]] * 8):
        with pytest.raises(ValueError):
            check_grid(attempt)


def make_parent(root, corpus):
    parent = profiles(True)[1]
    table = scores()
    locked = {"student": {"identity": "abc"}, "bytes": {"tensor_bytes": budget()["packed"]}}
    full = dict.fromkeys(KEYS, 0.0)
    rank_scores = {"full": full, **{k: v["delta"] for k, v in table.items()}}
    r = root / parent["name"]
    atomic(r / "binding.json", dict(action="execute", config=parent, identity="abc"))
    atomic(r / "exports/policy.json", locked)
    for i, (dom, row) in enumerate(anchors(corpus, parent), 1):
        payload = dict(
            domain=dom,
            source=row["src"],
            id=row["sha"],
            n=row["n"] - 1,
            scores=rank_scores,
            binding=fingerprint(locked),
            partition="train",
        )
        atomic(r / f"runs/rank_probe/{i:04d}.json", dict(payload=payload, sha=fingerprint(payload)))
    atomic(
        r / "runs/rank_probe.json",
        dict(
            partition="train",
            binding=fingerprint(locked),
            width=32,
            count=14,
            predictions=14 * 14,
            projections=table,
        ),
    )
    seal(r)
    return r


def test_parent_seal_and_provenance(tmp_path):
    corpus = fixture_corpus()
    c = profiles(rank=True)[1]
    with pytest.raises(FileNotFoundError):
        resolve(c, tmp_path, corpus, "abc")
    r = make_parent(tmp_path, corpus)
    resolved = resolve(c, tmp_path, corpus, "abc")
    assert resolved["rank_grid"] == allocate(scores())[0]
    plan = resolved["rank_plan"]
    assert len(plan["checks"]) == len(plan["anchors"]) == 14
    assert set(plan["checks"]).isdisjoint(plan["anchors"])
    with pytest.raises(ValueError, match="parent"):
        resolve(c, tmp_path, corpus, "wrong")
    p = r / "runs/rank_probe.json"
    x = read(p)
    x["projections"]["7.in_proj_z"]["delta"]["CE_answer"] += 0.5
    atomic(p, x)
    with pytest.raises(ValueError, match="artifact changed"):
        resolve(c, tmp_path, corpus, "abc")
    seal(r)
    with pytest.raises(ValueError, match="inconsistent"):
        resolve(c, tmp_path, corpus, "abc")
    x["partition"] = "independent"
    atomic(p, x)
    seal(r)
    with pytest.raises(ValueError, match="probe sample"):
        resolve(c, tmp_path, corpus, "abc")


def test_no_reuse_of_examples_or_aliases():
    corpus = fixture_corpus()
    c = profiles(rank=True)[1]
    subset = anchors(corpus, c)
    rows = validation_rows(corpus, c, subset)
    assert len(rows) == 14
    for r in corpus.units["train"][0]["rows"]:
        r["keys"] = ["shared"]
    with pytest.raises(ValueError, match="separate train"):
        validation_rows(corpus, c, subset)


def test_step_zero_before_training(tmp_path, monkeypatch):
    import torch

    from occ_distill.candidate_b import engine, rank_transfer

    corpus = fixture_corpus()
    c = profiles(rank=True)[1]
    make_parent(tmp_path, corpus)
    c = resolve(c, tmp_path, corpus, "abc")
    root = tmp_path / c["name"]
    teacher = SimpleNamespace(embed_tokens=torch.nn.Linear(1, 1))
    created = []

    def init(t, bank, cfg):
        assert t is teacher and bank is corpus
        student = torch.nn.Linear(1, 1)
        student.shift = int("rank_grid" in cfg)
        created.append((student.shift, student.weight.item()))
        return student

    def score(t, student, bank, row, profile, variants):
        assert not student.training and not variants
        assert row["sha"] in c["rank_plan"]["checks"]
        return {"full": dict.fromkeys(KEYS, 0.01 * student.shift)}

    monkeypatch.setattr(engine, "initialize", init)
    monkeypatch.setattr(rank_transfer, "probe_record", score)
    logged = []
    exp = SimpleNamespace(log_metrics=lambda stats, step: logged.append((stats, step)))
    actual = paired_initialization(teacher, corpus, c, root, exp)
    assert actual.training and actual.shift == 1
    assert created[0][1] == created[1][1] and [v[0] for v in created] == [0, 1]
    check = read(root / "runs/rank_check.json")
    assert check["partition"] == "train" and len(check["rows"]) == 14 and check["step"] == 0
    assert logged[0][0]["rank_check/delta_KL_answer"] == pytest.approx(0.01)
    broken = copy.deepcopy(c)
    broken["rank_plan"]["checks"][0] = "dev-id"
    with pytest.raises(ValueError, match="inputs changed"):
        paired_initialization(teacher, corpus, broken, root, exp)
