import re
from collections import Counter

import pytest
from occ_distill.evaluation.distractor_probe import ARMS, COUNT, digest, encode, schedule, make_plan
from occ_distill.evaluation.arithmetic_transfer import run


class Codec:
    eos_token_id = 1
    pad_token_id = 0

    def apply_chat_template(self, messages, **opts):
        assert len(messages) == 1 and messages[0]["role"] == "user" and not opts["enable_thinking"]
        return self.encode("user\n" + messages[0]["content"] + "\nassistant\n")

    def encode(self, text, **opts):
        return list(map(ord, text))

    def decode(self, ids, **opts):
        return "".join(chr(i) for i in ids if i > 1)


class Fake:
    def generate(self, prompts, cap, pad, eos):
        assert cap == 20 and pad == 0 and eos == {1} and len(prompts) == 16
        return [[49, 50, 51, 1] for _ in prompts]


def material(tok):
    p = make_plan()
    items = []
    for r in p:
        ids = tok.apply_chat_template(
            [dict(role="user", content=r["prompt"])], enable_thinking=False
        )
        items.append(
            dict(
                world=r["world"],
                side=r["side"],
                arm=r["arm"],
                prompt_ids=ids + tok.encode(r["prefix"]),
            )
        )
    items.sort(key=lambda r: len(r["prompt_ids"]))
    return p, items, dict(plan_sha256=digest(p), tokens_sha256=digest(items))


def test_balanced_distractors():
    x = list(schedule())
    assert len(x) == len({a * b for i, a, b, c, d in x}) == COUNT
    assert Counter((a * b % 2, c % 2) for i, a, b, c, d in x) == {
        (k, v): 24 for k in range(2) for v in range(2)
    }
    for _, a, b, c, d in x:
        assert 100 <= min(c, d) < max(c, d) < a * b < 1000 and c % 2 != d % 2
    table = {(r["world"], r["arm"], r["side"]): r for r in make_plan()}
    assert len(table) == 11 * COUNT
    for i, a, b, c, d in x:
        assert tuple(map(int, re.findall(r"\d+", table[i, "bare", 0]["prompt"]))) == (a, b)
        for arm in ARMS[1:]:
            left = table[i, arm, 0]
            right = table[i, arm, 1]
            assert left["prefix"] == right["prefix"]
            assert left["prompt"].replace(str(c), str(d)) == right["prompt"]
            assert sorted(map(int, re.findall(r"\d+", left["prompt"]))) == [a, b, c]
            assert str(a * b) not in left["prompt"] + left["prefix"]
        for side in range(2):
            assert table[i, "late", side]["prompt"] == table[i, "reminder", side]["prompt"]
            assert sorted(table[i, "late", side]["prompt"].split()) == sorted(
                table[i, "early", side]["prompt"].split()
            )


def test_complete_round_trip_and_output_verification():
    tok = Codec()
    plan, items, cfg = material(tok)
    assert items == encode(plan, tok, cfg)
    generated = run(Fake(), tok, items)
    assert len(generated) == len(plan) == 1056
    assert all(r["first"] == r["strict"] == 123 and not r["cut"] for r in generated)


@pytest.mark.parametrize("change", ["tokens", "order", "tamper", "legacy"])
def test_reject_modified_design(change):
    tok = Codec()
    plan, items, cfg = material(tok)
    if change == "tokens":
        cfg["tokens_sha256"] = "0" * 64
    elif change == "order":
        plan.reverse()
    elif change == "legacy":
        cfg["plan_sha256"] = "7" * 64
    else:
        plan[0]["prompt"] += " 900"
        cfg["plan_sha256"] = digest(plan)
    with pytest.raises(ValueError):
        encode(plan, tok, cfg)
