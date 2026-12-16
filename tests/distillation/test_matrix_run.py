"""Synthetic offline contract checks. No provider access or online logging."""

import csv
import json
from types import SimpleNamespace
from pathlib import Path

import pytest
from occ_distill.evaluation import matrix_run as runner
from occ_distill.evaluation import matrix_table as table
from occ_distill.evaluation import matrix_metrics as mm
from occ_distill.evaluation.matrix_search import Index


def test_budget_and_locks():
    for section in table.SCOPES:
        cfg = json.loads(Path(f"configs/distillation/matrix_{section}.json").read_text())
        runner.validate(cfg)
        assert cfg["trial"] == runner.plan(section)
        cfg["trial"]["arms"].pop()
        with pytest.raises(ValueError):
            runner.validate(cfg)


def test_final_extraction():
    assert mm.boxed(r"Step \boxed{1}, therefore \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert mm.boxed(r"\boxed{3") is None
    assert mm.math_norm(r"\dfrac{1}{2}") == mm.math_norm("0.5")
    assert mm.math_norm("(3,2)") != mm.math_norm("32")
    assert mm.math_norm("2+3") != mm.math_norm("5")
    g = dict(answer=mm.stamp("1023"), seen=False)
    r = dict(kind="gsm8k")
    assert mm.evaluate(r, g, "I solved it.\n#### 1,023", True)["score"]
    assert not mm.evaluate(r, g, "It is 1023", True)["score"]
    assert not mm.evaluate(r, g, "#### 1,023 or 4", True)["score"]
    assert mm.evaluate(
        dict(kind="math"), dict(answer=mm.stamp("1/2")), r"thus \boxed{\frac12}", True
    )["score"]
    assert not mm.evaluate(
        dict(kind="math"), dict(answer=mm.stamp("1/2")), r"thus \boxed{3", False
    )["score"]


def test_nested_typed_parallel():
    expected = mm.seal_calls(
        [{"artist": {"name": ["B", "A"], "length": ["", 3]}}, {"artist": {"name": ["A"]}}]
    )
    one = "<tool_call><function=artist><parameter=name>A</parameter></function></tool_call>"
    two = one.replace(">A<", ">B<")
    key = dict(expected=expected, category="parallel")
    q = dict(kind="bfcl", tools=[dict(name="artist")])
    assert mm.evaluate(q, key, one + two, True)["score"]
    assert not mm.evaluate(q, key, two + two, True)["score"]
    assert not mm.evaluate(q, key, one + two, False)["score"]
    assert not mm.evaluate(q, key, one, True)["score"]
    assert not mm.evaluate(q, key, "<tool_call>" + two, True)["valid"]
    assert not mm.evaluate(
        q, key, one.replace("</function>", "<parameter=name>A</parameter></function>") + two, True
    )["valid"]
    assert mm.evaluate(dict(q, kind="first"), key, one, True)["score"]
    assert mm.evaluate(dict(q, kind="irrelevance"), dict(key, expected=[]), "Please clarify", True)[
        "score"
    ]
    assert not mm.evaluate(dict(q, kind="irrelevance"), dict(key, expected=[]), "", True)["score"]
    z = mm.seal_calls([{"x": {"v": [True]}}])
    assert not mm.assignment([dict(name="x", arguments={"v": 1})], z)
    assert mm.normalize_argument("1.00") != mm.normalize_argument(1.0)


def test_mock_generation(tmp_path, monkeypatch):
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner.tracking, "log", lambda _: None)

    class Tokenizer:
        pad_token_id = 1
        eos_token_id = 2

        def decode(self, ids, **kwargs):
            assert ids == [33, 42]
            return "#### 999"

    e = SimpleNamespace(generate=lambda prompts, *args: [[33, 42, 2] for p in prompts])
    monkeypatch.setitem(runner.BUDGET, "gsm8k", (24, 1024, 1))
    data = runner.generate(
        e,
        "OCC",
        "gsm8k",
        [("z", [44], "abc")],
        Tokenizer(),
        dict(z={"kind": "gsm8k"}),
        dict(z=dict(answer=mm.stamp("999"), seen=False)),
    )
    assert data[0]["score"] == 1
    assert json.loads(next((tmp_path / "runs").glob("*.jsonl")).read_text())["tokens"] == [
        33,
        42,
        2,
    ]


def test_sparse_search_and_ties():
    pytest.importorskip("scipy")
    docs = [
        dict(docid=str(i), text=v) for i, v in enumerate(["a a b", "a", "c", "a", "a", "b", "d"])
    ]
    lookup = Index(docs[::-1], lambda docs: [d.split() for d in docs])
    assert [r["docid"] for r in lookup.search("a")][:4] == ["0", "1", "3", "4"]
    assert [r["docid"] for r in lookup.search("missing")] == list("01234")
    assert lookup.search("b c")[0]["docid"] == "2"


def test_joint_output_and_pairing(tmp_path):
    ref = table.scored([dict(id=1, score=1, cluster="x"), dict(id=2, score=0, cluster="x")])
    exp = table.scored([dict(id=2, score=1, cluster="x"), dict(id=1, score=1, cluster="x")])
    d = table.pair(ref, exp)
    assert d["clusters"] == 1 and d["pp"] == 50 and d["ci"] == [50.0, 50.0]
    with pytest.raises(ValueError):
        table.pair(ref, {"1": (1.0, "x")})
    with pytest.raises(ValueError):
        table.scored([dict(id=1, score=1), dict(id=1, score=1)])
    parts = []
    for key, tasks in table.SCOPES.items():
        timings = [dict(batch=b, length=n, tps=10.0, peak_gib=6.0) for b, n in runner.TIMING]
        models = {m: dict(weights=10, timing=timings) for m in table.MODELS}
        scores = {t: {m: dict(d, n=table.N[t]) for m in table.MODELS} for t in tasks}
        parts.append(
            dict(
                job="test",
                gpu="synthetic",
                release="test",
                section=key,
                tasks=scores,
                models=models,
            )
        )
    table.write_report(tmp_path, [])
    table.write_report(tmp_path, parts)
    assert len(list(csv.DictReader((tmp_path / "OCC-MLX.csv").open(encoding="utf-8-sig")))) == 105
    assert "3 из 3" in (tmp_path / "OCC-MLX.html").read_text(encoding="utf8")
    parts[0]["tasks"]["tinyArc"].pop("MLX-6")
    with pytest.raises(ValueError):
        table.write_report(tmp_path, parts)
