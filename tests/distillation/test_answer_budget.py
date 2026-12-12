from copy import deepcopy
from types import SimpleNamespace

import pytest
from occ_distill.evaluation.answer_budget import (
    STOPS,
    LIMITS,
    batches,
    extract,
    prompts,
    generate,
    prefixes,
    truncate,
    normalize,
)


def records():
    return dict(
        suite="tinyGSM8k",
        model="OCC",
        records=[
            dict(
                id=i,
                details=dict(
                    doc_id=i,
                    arguments=[
                        (
                            "." * (i % 3) + f"{i}\nAnswer:",
                            dict(until=list(STOPS), do_sample=False, temperature=0.0),
                        )
                    ],
                ),
            )
            for i in range(100)
        ],
    )


def encode(text):
    return [ord(c) + 1 for c in text]


def decode(ids, skip_special_tokens=True):
    return "".join(chr(x - 1) for x in ids if x)


def test_published_inputs_only():
    data = records()
    design = prompts(data, encode)
    assert all(set(row) == {"id", "prompt_sha256", "ids"} for row in design)
    x = deepcopy(data)
    for r in x["records"]:
        r["details"]["target"] = "unused"
        r["details"]["resps"] = [["#### 44"]]
        r["score"] = 1
    assert prompts(x, encode) == design
    x["records"][1]["details"]["arguments"][0][1].update(do_sample=True)
    with pytest.raises(ValueError):
        prompts(x, encode)
    x = deepcopy(data)
    x["records"][1]["details"]["arguments"] = x["records"][0]["details"]["arguments"]
    with pytest.raises(ValueError):
        prompts(x, encode)
    x["records"].pop()
    with pytest.raises(ValueError):
        prompts(x, encode)


def test_prefix_is_literal_token_slice_even_inside_number():
    first = "x" * 250 + "#### 9"
    trace = prefixes(encode(first + "0\nQuestion: #### 11") + [0], decode, 0)
    assert trace["128"]["answer"] is None
    assert trace["256"] == dict(
        text=first, answer="9", stop="budget", token_count=256, answer_at_edge=True
    )
    assert trace["512"]["answer"] == "90" and not trace["512"]["answer_at_edge"]
    assert trace["1024"] == trace["512"]
    assert trace["1024"]["stop"] == "stop"
    assert normalize("$1,000.") == normalize("work\n#### 1000")
    assert normalize("1.0") != normalize("1")
    assert extract("#### 32\n#### 58") == "32"
    assert extract("####32") is None
    assert extract(truncate("work</s>#### 42")) is None
    assert extract(truncate("#### -2.5<|im_end|>#### 10")) == "-2.5"


def test_reject_incomplete_or_duplicate_cases():
    for v in [[], [5, 0, 1], [9], [0, 0], [1] * 1025, [-1, 0]]:
        with pytest.raises(ValueError):
            prefixes(v, decode, 0)
    with pytest.raises(ValueError):
        batches([dict(id=1), dict(id=1)])


def test_each_prompt_decoded_once_with_fixed_budget_and_reordered():
    rows = prompts(records(), encode)
    seen = []

    def mock(inputs, n, pad, stop):
        assert (n, pad, stop) == (1024, 99, {0}) and 0 < len(inputs) <= 8
        seen.extend(inputs)
        return [encode("#### " + decode(v).splitlines()[0].lstrip(".")) + [0] for v in inputs]

    out = generate(
        SimpleNamespace(generate=mock),
        SimpleNamespace(decode=decode, pad_token_id=99, eos_token_id=0),
        rows,
    )
    assert seen == sorted([r["ids"] for r in rows], key=len)
    assert [r["id"] for r in out] == list(range(100))
    for r in out:
        for cap in LIMITS:
            item = r["prefixes"][str(cap)]
            assert item["answer"] == str(r["id"]) and item["stop"] == "eos"
    assert len(batches(rows)) == 13 and len(batches(rows)[-1]) == 4
