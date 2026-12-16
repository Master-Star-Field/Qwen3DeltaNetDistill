"""Exact exclusion runs before selection, without using benchmark scores."""

import json
from random import Random

import pytest
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.data.disjoint_eval import derive, separate
from occ_distill.data.holdout_guard import digest, validate_rows


def test_threshold_and_interior():
    middle = list(range(100, 164))
    train = [dict(ids=[10, 20, *middle, 30])]
    dev = [dict(ids=[93, *middle, 97]), dict(ids=[93, *middle[:-1], 97]), dict(ids=middle)]
    assert separate(train, dev) == [False, True, False]


def test_short_and_empty_fail_closed():
    valid = [dict(ids=list(range(65)))]
    for bad in ([], [dict(ids=[0] * 63)]):
        with pytest.raises(ValueError):
            separate(bad, valid)
        with pytest.raises(ValueError):
            separate(valid, bad)
    for width in (0, -1, None, True):
        with pytest.raises(ValueError):
            separate(valid, valid, width)


def test_against_brute_force():
    r = Random(215)
    for w in range(2, 10):
        for _ in range(20):
            rows = [dict(ids=r.choices(range(3), k=r.randrange(w, w + 20))) for i in range(8)]
            a, b = rows[:3], rows[3:]

            def chunks(row, w=w):
                return {tuple(row["ids"][i : i + w]) for i in range(len(row["ids"]) - w + 1)}

            expected = [not any(chunks(x) & chunks(y) for x in a) for y in b]
            assert separate(iter(a), b, w) == expected


def test_derivation_integrity(tmp_path):
    parent = tmp_path / "source"
    parent.mkdir()
    target = tmp_path / "disjoint"
    spec = {"splits": {}, "holdout": {"tiny": {"fixture": "hash"}}}
    for split, initial in (("train", [0]), ("validation", [10, 100])):
        path = parent / (split + ".jsonl")
        rows = [
            dict(
                ids=list(range(i, i + 80)),
                record_id=str(i),
                assistant=[False] * 80,
                recovery_domain="replay_3",
            )
            for i in initial
        ]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        spec["splits"][split] = dict(
            sha256=sha256(path), records=len(rows), tokens=80 * len(rows), removed=1
        )
    original = parent / "manifest.json"
    atomic_json(original, spec)
    pin = sha256(original)
    with pytest.raises(ValueError, match="identity"):
        derive(parent, target, expected="untrusted")
    assert not target.exists()
    derive(parent, target, expected=pin)
    new = json.loads((target / "manifest.json").read_text())
    validate_rows(target, new)
    assert sha256(original) == pin
    assert new["exact_overlap"]["retained_sha256"] == digest(["100"])
    assert new["holdout"] == spec["holdout"]
    assert new["splits"]["train"] == spec["splits"]["train"]
    assert new["splits"]["validation"]["removed"] == 2
    assert new["splits"]["validation"]["tokens"] == 80
    with pytest.raises(ValueError, match="fresh sibling"):
        derive(parent, target, expected=pin)
    (parent / "train.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Changed train"):
        derive(parent, tmp_path / "other", expected=pin)


def test_prefix_controls_against_exhaustive_search():
    from occ_distill.training.prefix_overlap import prefix_table

    r = Random(299)

    def row(i):
        return dict(
            ids=[r.choice([0, 5, 256, 255, 1_000_000]) for _ in range(r.randint(12, 82))],
            record_id=str(i),
            recovery_domain="math",
        )

    train = [row(i) for i in range(77)]
    dev = [row(i) for i in range(111, 159)]

    def brute(a, b):
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return n

    baseline = [max(brute(x["ids"], y["ids"]) for y in train) for x in dev]
    scans = prefix_table(train, dev, threshold=3)
    assert [r["width"] for r in scans] == baseline
    assert [r["excluded"] for r in scans] == [n - 1 if n >= 3 else 0 for n in baseline]
    contained = dict(train[0], ids=train[0]["ids"][:-1])
    with pytest.raises(ValueError, match="repeated"):
        prefix_table(train, [contained])
    audit = prefix_table(train, [contained], audit_contained=True)
    assert audit[0]["excluded"] == len(contained["ids"]) - 1
