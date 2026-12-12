import copy
import json
from pathlib import Path
from itertools import product

import pytest
from occ_distill.data.transfer_exam import make_exam, verify_exam
from occ_distill.evaluation.transfer_exam import (
    VARIANTS,
    counts,
    encode,
    classify,
    generate,
    identity,
)
from occ_distill.evaluation.transfer_suite import validate


def config():
    return json.loads(Path("configs/distillation/trace_transfer.json").read_text())


def test_complete_lock():
    cfg = config()
    rows = make_exam()
    seal = verify_exam(rows)
    assert seal["prompts"] == 576 and seal["worlds"] == 288
    assert seal["sha256"] == cfg["exam"]["sha256"]
    assert rows == make_exam()
    assert list(cfg["models"]) == VARIANTS
    assert validate(cfg) == {}
    assert set(r["target"] for r in rows).isdisjoint({0, -1})
    for key in ("seed", "tokens", "batch", "sha256", "limits", "input_sha256"):
        wrong = copy.deepcopy(cfg)
        wrong["exam"][key] = -1 if isinstance(wrong["exam"][key], int) else ""
        with pytest.raises(ValueError):
            validate(wrong)
    bad = copy.deepcopy(cfg)
    bad.pop("exam")
    with pytest.raises(ValueError):
        validate(bad)


def test_all_labels():
    rows = make_exam()
    for task in rows:
        a, b, n, z = task["operands"]
        k, v = task["family"], task["view"]
        if k == "capacity":
            y = sum([b] * n) + z
            assert y % a
            t = y // a if v else -(-y // a)
        elif k == "assembly":
            t = sum(a for _ in range(b * n + z))
        else:
            t = sum([b] * n) + (-z if v else z) - a
        assert t == task["target"]
    for index, key in product((0, 193, 385), ("target", "prompt", "world")):
        bad = copy.deepcopy(rows)
        if key == "prompt":
            bad[index][key] = bad[index][key].replace(" ", ".")
        else:
            bad[index][key] += 1
        with pytest.raises(ValueError):
            verify_exam(bad)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("#### 42", "right"),
        ("#### 042", "right"),
        ("####42", "cosmetic"),
        ("#### 4.2", "format"),
        ("#### 42.0", "cosmetic"),
        ("#### 42.1", "format"),
        ("#### 42\n#### 42", "format"),
        ("42", "format"),
        ("#### 41", "wrong"),
        ("calc\n#### 42\nignored", "format"),
        ("#### -4", "wrong"),
        ("####42.5", "format"),
    ],
)
def test_one_final_line(answer, expected):
    assert classify(answer, True, 42) == expected
    assert classify(answer, False, 42) == "limit"


class Tokenizer:
    pad_token_id = 1
    eos_token_id = 2

    def apply_chat_template(self, turns, **kw):
        assert len(turns) == 1 and turns[0]["role"] == "user"
        assert kw == dict(
            tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=False
        )
        return list(turns[0]["content"].encode("utf-8"))

    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens
        return str(tokens[0])


class Echo:
    def generate(self, prompts, cap, pad, eos, graph):
        assert cap == 512 and pad == 1 and eos == {2} and graph
        return [[len(p), 2] for p in prompts]


def test_batching_never_exposes_labels():
    tok = Tokenizer()
    rows = make_exam()
    p = encode(rows, tok)
    assert identity(rows, p)["tokens"] == sum(map(len, p))
    with pytest.raises(ValueError):
        identity(rows, p[:-1] + p[:1])
    hidden = [dict(prompt=r["prompt"]) for r in rows]
    assert p == encode(hidden, tok)
    result = generate(Echo(), tok, p)
    assert [int(r["text"]) for r in result] == list(map(len, p))
    assert all(r["complete"] for r in result)
    assert counts(rows, result)["512"]["exact"] == 0
    for i, (r, answer) in enumerate(zip(rows, result, strict=True)):
        answer.update(text="#### " + str(r["target"]), generated=[1] * (256 + i % 2))
    values = counts(rows, result)
    assert values["256"]["exact"] == 288 and values["256"]["joint"] == 0
    assert values["512"]["exact"] == 576 and values["512"]["joint"] == 288


def test_reject_early_stop_without_eos():
    class Early(Echo):
        def generate(self, prompts, *args, **kwargs):
            return [[42] for _ in prompts]

    with pytest.raises(ValueError):
        generate(Early(), Tokenizer(), [[9], [4]])
