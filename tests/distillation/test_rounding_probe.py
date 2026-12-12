import json
import hashlib
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path

import pytest
from occ_distill.evaluation import rounding_probe as r
from occ_distill.models.tied_vocab import FrozenVocabulary, tied_scores

import torch


def profile():
    return json.loads(Path("configs/distillation/rounding_probe.json").read_text())


def test_pinned_design():
    cfg = profile()
    r.validate(cfg)
    for target, key, value in [
        (cfg, "answers", "0" * 64),
        (cfg["unseen"], "arm", "B"),
        (cfg["projection"], "OCC", cfg["projection"]["Core"]),
        (cfg["projection"]["Core"], "origin", 44),
        (cfg["projection"]["Packed"]["receipt"], "baseline", "a" * 64),
        (cfg["projection"]["Core"]["receipt"], "offsets_sha256", "c" * 64),
    ]:
        old = target[key]
        target[key] = value
        with pytest.raises(ValueError):
            r.validate(cfg)
        target[key] = old
    r.validate(cfg)


def test_questions_ignore_answers_and_reject_alignment_drift():
    def row(i):
        text = f"Prompt {i}."
        return dict(
            id=i,
            details=dict(
                doc_id=i,
                prompt_hash=hashlib.sha256(text.encode()).hexdigest(),
                arguments=[[text, " " + s] for s in "ABCD"],
                target=1,
            ),
        )

    rows = [row(i) for i in range(100)]

    def encode(s):
        return list(map(ord, s.replace(" ", "")))

    expected = r.questions(rows, encode)
    assert expected[1] == [65, 66, 67, 68] and len(expected[0]) == 100
    rows[0]["details"]["target"] = 2
    assert r.questions(rows, encode) == expected
    for tampered in [rows[:-1], list(reversed(rows))]:
        with pytest.raises(ValueError):
            r.questions(tampered, encode)
    changed = deepcopy(rows)
    changed[0]["details"]["arguments"][1][1] = " C"
    with pytest.raises(ValueError):
        r.questions(changed, encode)
    with pytest.raises(ValueError):
        r.questions(rows, lambda s: list(map(ord, s)))
    with pytest.raises(ValueError):
        r.questions(rows, lambda s: [1])
    rows[0]["details"]["prompt_hash"] = "wrong"
    with pytest.raises(ValueError):
        r.questions(rows, encode)


def test_rounding_separates_a_tie_without_changing_activation():
    h = torch.tensor([[16.0, 1.0]], dtype=torch.bfloat16)
    table = torch.tensor([[1.0, 0.0], [1.0, 0.015625]], dtype=torch.bfloat16)
    observed = torch.tensor([[16.0, 16.0]], dtype=torch.bfloat16)
    reference, cast = r.project(h, table, observed)
    row = dict(native=observed[0].tolist(), double=reference[0].tolist(), cast=cast[0].tolist())
    assert row["double"] == [16.0, 16.015625]
    assert r.counts([row]) == dict(examples=1, tied=1, flips=1, recast_match=1)
    for bad in [h.float(), h[0], h[:, :1], h * float("inf"), h[:0]]:
        with pytest.raises(ValueError):
            r.project(bad, table, observed)
    with pytest.raises(ValueError):
        r.project(h, table, observed[:, :1])


class Tiny:
    prefill_tokens = 256
    cache_quantum = 2048
    prefill_layout = "standard"

    def __init__(self, quant):
        table = torch.nn.Embedding(128, 64, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.model = SimpleNamespace(
            norm=torch.nn.Identity(), embed_tokens=FrozenVocabulary(table) if quant else table
        )

    def prefill(self, prompts, limit, pad):
        assert len(prompts) == 16 and limit == 1 and pad == 0
        table = self.model.embed_tokens
        h = table(torch.tensor([[p[-1]] for p in prompts]))
        self.model.norm(h * 0)
        return tied_scores(table, self.model.norm(h)[:, -1])


@pytest.mark.parametrize("quant", [True, False])
@pytest.mark.parametrize("suite", ["tinyMMLU", "CommonsenseQA", "BoolQ"])
def test_eval_alignment_and_hook_lifetime(quant, suite):
    engine = Tiny(quant)
    n, width = {"tinyMMLU": (100, 4), "CommonsenseQA": (256, 5), "BoolQ": (256, 2)}[suite]
    rows = [
        dict(
            ids=[i % 127] * (i % 10 + 1),
            id=i if n == 100 else i // 2,
            view=i % 2,
            prompt_hash=str(i),
        )
        for i in range(n)
    ]
    labels = list(range(width))
    item = r.evaluate(engine, rows, labels, suite, 0)
    assert item["summary"]["examples"] == n
    assert all(x["duplicate"] for x in item["records"])
    assert all(len(x["double"]) == width for x in item["records"])
    assert not engine.model.norm._forward_hooks
    with pytest.raises(ValueError):
        r.evaluate(engine, rows[:-1], labels, suite, 0)
    engine.prefill_tokens = 257
    with pytest.raises(ValueError):
        r.evaluate(engine, rows, labels, suite, 0)


def test_hook_removed_when_forward_fails():
    engine = Tiny(False)

    def abort(*_):
        raise RuntimeError("interrupted")

    engine.prefill = abort
    with pytest.raises(RuntimeError):
        r.one_batch(engine, [dict(ids=[1])] * 16, [0, 1], 0, repeat=1)
    assert not engine.model.norm._forward_hooks
