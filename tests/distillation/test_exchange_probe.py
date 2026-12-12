import itertools
from collections import Counter

import pytest
from occ_distill.data.holdout_guard import digest
from occ_distill.data.loop_curriculum import example
from occ_distill.evaluation.exchange_probe import FORMAT, run, world, encode


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, turns, **opts):
        assert len(turns) == 1 and turns[0]["role"] == "user" and not opts["enable_thinking"]
        return self.encode(turns[0]["content"])

    def decode(self, ids, **_):
        return "".join(chr(i) for i in ids if i > 1)

    def encode(self, text, **_):
        return list(map(ord, text))


class Model:
    def generate(self, prompts, cap, pad, eos):
        assert len(prompts) == 16 and cap == 20 and eos == {1} and pad == 0
        return [[ord("7"), 1] for _ in prompts]

    def release_batch(self):
        pass

    def score_completions(self, prompts, sequences, pad, temperature):
        assert temperature == 1 and len(sequences) == 16
        assert all(prompts[k] == prompts[k + 1] for k in range(0, 16, 2))
        return [[-0.31] * len(s) for s in sequences]


def task(i):
    return example("policy_dev", "math", 14 + 16 * i, 7927)


def test_controlled_pairs_without_answer_dependency():
    for i in range(36):
        obj = task(i)
        rows = world(obj)
        assert (
            len(rows) == 12
            and rows[0]["body"] + "\n".join(obj["prompt"].splitlines()[-1:]) == obj["prompt"]
        )
        assert rows == world({**obj, "target": "invalid", "solution": "invalid"})
        assert Counter(r["study"] for r in rows) == {"binding": 8, "direction": 4}
        assert len({r["body"] for r in rows}) == 12
        for j, k in itertools.chain(
            zip(range(4), range(4, 8), strict=True), zip(range(8, 10), range(10, 12), strict=True)
        ):
            a, b = rows[j], rows[k]
            assert a["body"] != b["body"] and a["options"] == b["options"]
            assert a["reverse"] == b["reverse"] and a["cost"] == b["cost"]
        for r in rows[8:]:
            a, b = r["options"]
            assert a.rsplit("*", 1)[0] == b.rsplit("/", 1)[0]
            assert b.endswith(a.split("*")[-1])
    for change in (dict(split="train"), dict(family="round_up"), dict(id="z")):
        with pytest.raises(ValueError):
            world(task(0) | change)
    text = task(0)["prompt"].replace("red counters buy", "dog counters buy")
    with pytest.raises(ValueError):
        world(task(0) | dict(prompt=text, id=digest(text)))


def test_expression_alignment_and_generation():
    rows = [r for i in range(4) for r in world(task(i))]
    tokenizer = Tokenizer()
    data = encode(rows, tokenizer)
    results = run(Model(), tokenizer, data)
    assert len(results) == 48
    for i, (r, p) in enumerate(zip(results, rows, strict=True)):
        assert r["index"] == i and r["strict"] == 7
        assert tokenizer.decode(r["prompt_ids"]) == p["body"] + FORMAT + "####"
        assert len(r["logp"][0]) == len(r["choices"][1]) == len(r["logp"][1])
    rows[0]["options"][1] += "0"
    with pytest.raises(ValueError, match="equal-length"):
        encode(rows, tokenizer)
    with pytest.raises(ValueError):
        run(Model(), tokenizer, data[:-1])
    engine = Model()
    engine.score_completions = lambda *args, **kwargs: [[float("inf")]] * 16
    with pytest.raises(ValueError):
        run(engine, tokenizer, data)
