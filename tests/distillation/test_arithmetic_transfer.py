from types import SimpleNamespace

import pytest
from occ_distill.data.holdout_guard import digest
from occ_distill.evaluation.arithmetic_transfer import (
    ARMS,
    SUFFIX,
    run,
    parse,
    plan_item,
    encode_plan,
)


def task(family="exchange"):
    q = (
        "A game uses 5 red for a blue, 6 blue per gold. Need 3 gold and 16 blue."
        if family == "exchange"
        else "Put 7 stacks of 4 plus 1 extra into boxes of 13."
    )
    text = "The night report.\n" + q + "\n" + SUFFIX
    return dict(prompt=text, id=digest(text), kind="math", split="policy_dev", family=family)


def test_no_labels_and_no_training_rows():
    for fam, formula, partial in [
        ("exchange", "5 * (6 * 3 + 16)", "5 * 34"),
        ("round_up", "ceil((7 * 4 + 1) / 13)", "ceil(29 / 13)"),
    ]:
        one = task(fam)
        row = plan_item(one)
        assert plan_item(dict(one, target="0", solution="not a real answer")) == row
        a = row["inputs"]
        assert tuple(a) == ARMS
        assert formula in a["plan"] and partial in a["partial"] and partial in a["bare_last"]
        assert formula not in a["story"] and partial not in a["story"]
        assert "night report" not in a["bare_product"] and "night report" not in a["bare_last"]
        with pytest.raises(ValueError):
            plan_item(dict(one, split="policy"))
        with pytest.raises(ValueError):
            plan_item(dict(one, prompt=one["prompt"] + " extra"))
    with pytest.raises(ValueError):
        plan_item(task("replacement"))


@pytest.mark.parametrize(
    ("txt", "a", "b"),
    [
        (" 1,124.\n", 1124, 1124),
        ("210 items", 210, None),
        ("31 = 31", 31, None),
        ("0", 0, 0),
        (" -2", -2, -2),
        ("3.141", None, None),
        ("124,12", None, None),
        ("$70", None, None),
        ("2\n4", 2, None),
        ("", None, None),
        ("003", None, None),
        ("1,234,555", 1234555, 1234555),
    ],
)
def test_number_parsing(txt, a, b):
    assert parse(txt) == dict(first=a, strict=b)


def test_exhaustive_balanced_requests_no_hard_cut_success():
    def template(chat, **kw):
        assert len(chat) == 1 and chat[0]["role"] == "user" and not kw["enable_thinking"]
        return list(map(ord, chat[0]["content"]))

    tok = SimpleNamespace(
        apply_chat_template=template,
        pad_token_id=1,
        eos_token_id=0,
        encode=lambda s, **kw: list(map(ord, s)),
        decode=lambda ids, **kw: "".join(chr(i) for i in ids if i),
    )
    plan = encode_plan([plan_item(task()), plan_item(task("round_up"))], tok)
    assert len(plan) == 12 and all(tok.decode(r["prompt_ids"]).endswith("####") for r in plan)

    def generate(prompts, n, pad, eos):
        assert n == 20 and eos == {0}
        return [[49, 0]] * (len(prompts) - 1) + [[49] + [32] * 19]

    out = run(SimpleNamespace(generate=generate), tok, plan)
    assert len(out) == 12 and sum(x["strict"] is not None for x in out) == 11
    assert out[-1]["first"] == 1 and out[-1]["cut"] and out[-1]["strict"] is None
