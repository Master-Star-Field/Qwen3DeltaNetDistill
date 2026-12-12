import json
from pathlib import Path

import pytest
from occ_distill.evaluation import delivery_probe as d


def plan():
    return json.loads(Path("configs/distillation/delivery_probe.json").read_text())


def test_readout_control():
    cfg = plan()
    d.validate(cfg)
    for k, v in [
        ("controls", {}),
        ("models", {}),
        ("limits", [128, 512]),
        ("question_source", "../test"),
        ("question_sha256", "a" * 64),
        ("design_sha256", "a" * 64),
        ("batch", 4),
        ("seed", 0),
        ("unseen", {}),
        ("active_groups", list(range(4))),
    ]:
        with pytest.raises(ValueError):
            d.validate(dict(cfg, **{k: v}))
    for k in ["Vocab", "Init", "Loop", "OCC"]:
        with pytest.raises(ValueError):
            d.validate(dict(cfg, delivery=dict(cfg["delivery"], **{k: cfg["delivery"]["Shared"]})))
    with pytest.raises(ValueError):
        d.validate(dict(cfg, delivery=dict(reversed(list(cfg["delivery"].items())))))


def test_delivered_answer_counts():
    rows = [
        dict(
            id=i,
            prefixes={str(t): dict(answer="0" if i < t // 10 else None) for t in d.budget.LIMITS},
        )
        for i in range(100)
    ]
    assert d.summary(rows) == {
        "parsed_128": 12,
        "parsed_256": 25,
        "parsed_512": 51,
        "parsed_1024": 100,
    }
    for r in [rows[:-1], list(reversed(rows)), rows * 2]:
        with pytest.raises(ValueError):
            d.summary(r)


def test_prompt_tokens_logged_from_generation_only(tmp_path, monkeypatch):
    cfg = plan()
    rows = [dict(id=i, ids=[i + 1], prompt_sha256="0" * 64) for i in range(100)]
    path = tmp_path / "prior.json"
    path.write_text("{}")
    monkeypatch.setattr(d.budget, "prompts", lambda *_: rows)
    with pytest.raises(ValueError):
        d.prompt_plan(path, lambda text: [])
    monkeypatch.setattr(d, "PLAN", d.budget.digest(rows))
    prompts = d.prompt_plan(path, lambda text: [])

    class Engine:
        def generate(self, prompts, limit, pad, eos):
            assert limit == 1024 and pad == 11 and eos == {101}
            return [[p[0]] + [1] * 255 + [2, 101] for p in prompts]

    class Tokenizer:
        eos_token_id = 101
        pad_token_id = 11

        def decode(self, ids, skip_special_tokens):
            return "#### 4" if len(ids) > 256 else "####"

    results = d.budget.generate(Engine(), Tokenizer(), prompts)
    assert d.summary(results) == {
        "parsed_128": 0,
        "parsed_256": 0,
        "parsed_512": 100,
        "parsed_1024": 100,
    }
    assert cfg["limits"] == list(d.budget.LIMITS)
