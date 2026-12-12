import re
import copy
from collections import Counter

import pytest
from occ_distill.data.fresh_ruler import (
    BUDGETS,
    LENGTHS,
    paired,
    render,
    strict,
    variants,
    read_list,
    token_lock,
)
from occ_distill.evaluation.fresh_ruler import evaluate, measures


def example(i):
    x = [chr(ord("a") + n) + "leaf" for n in range(10)]
    words = x * 30 + ["pine", "cedar", "fir"] * 3
    return dict(
        input=f"Demonstration {i}\n1. aleaf 2. bleaf\nQuestion: Twice?\nMemorize the items.\n"
        + render(words)
        + "\nQuestion: Most frequent?",
        answer_prefix="Answer:",
        outputs=x,
        index=i,
    )


def ids(text):
    return [int.from_bytes(t.encode(), "big") for t in text.split()]


def examples():
    return [r for idx in range(30) for r in variants(example(idx), LENGTHS[idx // 10], idx, ids)]


def test_paired_mutation_and_guards():
    z = examples()
    lock = token_lock({}, [], z, lambda r: ids(r["input"]))
    assert lock["frequency"]["rows"] == 180
    for r in z:
        prefix, words = read_list(r["input"])
        assert prefix[1] == "1. aleaf 2. bleaf" and len(words) == 309
        f = Counter(words)
        a, b = r["a"], r["b"]
        assert f[a] + f[b] == 60 and abs(f[a] - f[b]) == 2 * r["gap"]
        if r["kind"] == "count":
            assert int(r["target"]) == f[a]
        else:
            assert r["target"] == max((a, b), key=f.get)
            assert re.findall('"([a-z]+)"', r["input"]) == [r["first"], r["last"]]
    with pytest.raises(ValueError):
        token_lock({}, [], z, lambda r: [0, 1])
    with pytest.raises(ValueError):
        token_lock({}, [], z, lambda r: [0] * (3 + r["view"]))
    with pytest.raises(ValueError):
        token_lock({}, [], z, lambda r: [0] * 40000)


def test_wrong_population():
    x = example(2)
    x["outputs"][-1] = "pine"
    with pytest.raises(ValueError):
        variants(x, 4096, 2, ids)
    with pytest.raises(ValueError):
        read_list("no list here")
    with pytest.raises(ValueError):
        read_list(example(0)["input"].replace("2. bleaf 3.", "2. bleaf 7."))
    with pytest.raises(ValueError):
        variants(example(0), 4096, 0, lambda s: [0] * (1 + ord(s[1])) if len(s) < 12 else ids(s))


def test_exact_and_ambiguous():
    x = examples()
    for r in x:
        pred = strict(r, r["target"], True)
        r.update(prediction=pred, correct=pred == r["target"])
        assert strict(r, r["target"], False) is None
        assert strict(r, r["target"] + ".", True) is None
        assert strict(r, r["target"] + " and another", True) is None
    v = paired(x)
    assert (v["pairs_correct"], v["increasing"], v["four_choices"], v["stable_word"]) == (
        30,
        30,
        30,
        60,
    )
    x[0].update(prediction=None, correct=False)
    x[1].update(prediction=None, correct=False)
    w = paired(x)
    assert w["invalid"] == 2 and w["pairs_correct"] == w["four_choices"] == 29
    with pytest.raises(ValueError):
        paired(x[:-1])
    x[-1] = x[-2]
    with pytest.raises(ValueError):
        paired(x)


def test_first_option_cannot_pass():
    x = examples()
    for r in x:
        v = "30" if r["kind"] == "count" else r["first"]
        r.update(prediction=v, correct=v == r["target"])
    p = paired(x)
    assert p["same"] == 30 and p["word_correct"] == 60 and p["consistent_first"] == 60
    assert p["four_choices"] == p["pairs_correct"] == p["stable_word"] == 0


def test_balanced_extension():
    rows = [
        dict(kind=k, context_length=n, id=f"{k}-{n}-{j}", score=(j + 1) / 10)
        for n in LENGTHS
        for k in BUDGETS
        for j in range(10)
    ]
    assert measures(rows)["overall"] == pytest.approx(0.55)
    with pytest.raises(ValueError):
        measures(rows[:-1])
    rows[0]["score"] = 1.001
    with pytest.raises(ValueError):
        measures(rows)


class Dummy:
    eos_token_id = 1
    pad_token_id = 2

    def apply_chat_template(self, items, **kwargs):
        return items[0]["content"]

    def __call__(self, prompt, **kwargs):
        from types import SimpleNamespace

        return SimpleNamespace(input_ids=ids(prompt))

    def decode(self, t, **kwargs):
        return " 2926 and 8093" if t[0] == 7 else "30"

    def generate(self, prompts, max_new, pad_id, eos_ids):
        return [[7, 1] if max_new == 128 else [3, 1] for _ in prompts]


def test_batched_response_boundaries():
    fake = Dummy()
    rows = [
        dict(
            input="hello",
            id=i,
            context_length=4096,
            targets=["2926", "8093", "8000", "7000"],
            answer_prefix="prefix",
            budget=128,
        )
        for i in range(5)
    ]
    out = evaluate(fake, fake, rows)
    assert all(r["score"] == 0.5 and r["complete"] for r in out)
    freq = copy.deepcopy(examples()[::6][:5])
    out = evaluate(fake, fake, freq, budget=24)
    assert all(r["prediction"] == "30" and not r["correct"] for r in out)
    fake.generate = lambda *args: [[7, 1, 1]] * 5
    with pytest.raises(ValueError):
        evaluate(fake, fake, rows)
    rows.pop()
    with pytest.raises(ValueError):
        evaluate(fake, fake, rows)
