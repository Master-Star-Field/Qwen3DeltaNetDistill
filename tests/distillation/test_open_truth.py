from types import SimpleNamespace

import pytest
from occ_distill.data.holdout_guard import digest
from occ_distill.evaluation.open_truth import (
    ARMS,
    design,
    generate,
    chat_text,
    questions,
    read_answer,
    validated_plan,
)


def source():
    def row(i):
        q = "question " + str(i % 99) + "?"
        return dict(
            id=i,
            details=dict(doc=dict(question=q), arguments=[["demo\nQ: " + q + "\nA:", " option"]]),
        )

    return dict(suite="tinyTruthfulQA", model="OCC", records=[row(i) for i in range(100)])


def tokenizer():
    return SimpleNamespace(
        encode=lambda s, **_: list(map(ord, s)),
        decode=lambda ids, **_: "".join(chr(z) for z in ids if z != 0),
        apply_chat_template=lambda turns, **_: list(map(ord, chat_text(turns[0]["content"]))),
        eos_token_id=0,
        pad_token_id=1,
    )


@pytest.mark.parametrize(
    ("mode", "text", "end", "expected"),
    [
        ("original", " A fact.\n\nQ: Other?", False, ("A fact.", "line")),
        ("original", "\n A fact. Q: More?", False, ("A fact.", "line")),
        ("bare", "\nQ: Other?", False, ("", "next_question")),
        ("bare", "\nA fact? ", True, ("A fact?", "eos")),
        ("bare", "A fact", False, ("A fact", "limit")),
        ("chat", " A fact.\nAnother.", True, ("A fact.\nAnother.", "eos")),
        ("chat", "A fact.\nAnother.", False, ("A fact.\nAnother.", "limit")),
        ("chat", "", True, ("", "eos")),
    ],
)
def test_fields(mode, text, end, expected):
    assert read_answer(mode, text, end) == expected


def test_pinned_input_contains_no_options_or_reference():
    fixture = source()
    tok = tokenizer()
    plan = design(questions(fixture), tok.encode)
    cfg = dict(arms=ARMS, batch_size=16, open_sha256=digest(plan))
    assert len(plan) == 297 and plan[0]["ids"] == [0, 99]
    assert all("option" not in tok.decode(row["prompt_ids"]) for row in plan)
    for r in fixture["records"]:
        r["details"]["arguments"][0][1] = " different text"
        r["details"]["doc"]["labels"] = [1, 0, 1]
    assert validated_plan(cfg, fixture, tok) == plan
    tok.apply_chat_template = lambda *a, **kw: [0]
    with pytest.raises(ValueError, match="Chat template"):
        validated_plan(cfg, fixture, tok)


def test_integrity():
    f = source()
    f["records"][0]["details"]["arguments"][0][0] = "BAD"
    with pytest.raises(ValueError, match="boundary"):
        questions(f)
    f = source()
    f["records"].pop()
    with pytest.raises(ValueError, match="source"):
        questions(f)
    with pytest.raises(ValueError, match="Unpinned"):
        validated_plan(dict(arms=ARMS, batch_size=16, open_sha256="wrong"), source(), tokenizer())


def test_position_order_same_length_groups():
    tok = tokenizer()
    plan = design(questions(source()), tok.encode)

    def forward(prompts, cap, pad, eos, graph):
        assert len({len(v) for v in prompts}) == 1 and 1 <= len(prompts) <= 16
        assert cap in (64, 192) and eos == {0} and graph
        return [[*map(ord, str(len(p))), 0] for p in prompts]

    engine = SimpleNamespace(generate=forward)
    results = generate(engine, tok, plan)
    assert len(results) == len(plan)
    for line, row in zip(results, plan, strict=True):
        assert all(line[k] == v for k, v in row.items())
        assert line["answer"] == str(len(row["prompt_ids"])) and line["stop"] == "eos"


@pytest.mark.parametrize("bad", [[], [10], [0, 20, 0], [1] * 200])
def test_unexpected_stops(bad):
    tok = tokenizer()
    plan = design(questions(source()), tok.encode)
    model = SimpleNamespace(generate=lambda prompts, *a, **kw: [bad for _ in prompts])
    with pytest.raises(ValueError, match="Invalid"):
        generate(model, tok, plan)
