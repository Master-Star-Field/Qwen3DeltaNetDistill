import re

import pytest
from occ_distill.data.diagnostic_pairs import (
    FAMILIES,
    verify_pairs,
    paired_prompts,
    summarize_pairs,
)


def test_labels_from_text_only():
    rows = list(paired_prompts(5042, 64))
    verify_pairs(rows, 64)
    assert rows == list(paired_prompts(5042, 64))
    assert len(rows) == len(FAMILIES) * 64 * 4
    for r in rows:
        prompt = r["prompt"].split("\nA) ")[0]
        if r["kind"] in ("arithmetic", "narrative"):
            n, c, d = map(int, re.findall(r"\d+", prompt))
            expected = str(n * c - d)
        elif r["kind"] in ("one_fact", "many_facts"):
            records = dict(re.findall(r"Cabinet (\d+) bears seal (\d+)\.", prompt))
            expected = records[re.search(r"belongs to cabinet (\d+)", prompt)[1]]
        else:
            colors = re.findall(r"Crate \d+ is (\w+)\.", prompt)
            color = re.search(r"inventory is (\w+)\.", prompt)[1]
            assert len(colors) == 5
            expected = "Yes" if all(c == color for c in colors) else "No"
        assert r["choices"]["AB".index(r["target"])] == expected
    with pytest.raises(ValueError):
        verify_pairs(rows[1:], 64)


def test_fixed_letter_preference_cancelled():
    rows = list(paired_prompts(3107, 4))
    for r in rows:
        r.update(logit_a=5 + (1 if r["target"] == "A" else -1), logit_b=0, letter_mass=0.8)
    result = summarize_pairs(rows, 4)
    for v in result.values():
        assert v["mean"]["accuracy"] == 0.5
        assert v["mean"]["both_correct"] == 1
        assert v["mean"]["a_preference"] == 1
        assert v["mean"]["correct_all_orders"] == 0
        assert v["mean"]["signed_margin"] == 1
    for r in rows:
        r["logit_a"] = 2
    for v in summarize_pairs(rows, 4).values():
        assert v["mean"]["both_correct"] == 0 and v["mean"]["decision_tie"] == 1


def test_diagnostic_render_does_not_expose_answers():
    from occ_distill.evaluation.paired_reasoning import prompts, action_ids, equal_batches

    class Codec:
        def apply_chat_template(self, messages, **kwargs):
            assert messages == [{"role": "user", "content": "neutral"}]
            assert not kwargs["enable_thinking"]
            return [5, 7]

        def encode(self, x, **kwargs):
            return [1 if x == "A" else 2]

    data = [{"split": "diagnostic", "prompt": "neutral", "target": "A", "solution": "secret"}]
    assert prompts(Codec(), data) == [(0, [5, 7])]
    assert action_ids(Codec()) == [1, 2]
    batches = list(equal_batches([(0, [1]), (1, [2]), (2, [3]), (3, [4, 5])], 2))
    assert [len(g) for g in batches] == [2, 1, 1]


def test_pair_scoring_permutation_and_support():
    from types import SimpleNamespace

    from occ_distill.evaluation.paired_reasoning import check_parity, measure_pairs, paired_worlds

    import torch

    class Engine:
        model = SimpleNamespace(embed_tokens=torch.nn.Embedding(7, 7))

        def prefill(self, ids, n, pad):
            return torch.tensor([[2.0, float(x[-1]), -3.0] for x in ids])

    inputs = [(2, [1]), (0, [3, 4]), (1, [5, 3])]
    samples = measure_pairs(Engine(), [{"id": i} for i in range(3)], inputs, [1, 2], 0, 4)
    assert [s["logit_a"] for s in samples] == [4, 3, 1]
    assert [s["argmax_is_letter"] for s in samples] == [True, True, False]
    assert samples[2]["p_a"] > samples[2]["letter_mass"]
    with pytest.raises(ValueError):
        check_parity(samples, samples[::-1])
    a = {f: {"worlds": [dict(world=w, both_correct=0) for w in range(5)]} for f in FAMILIES}
    b = {f: {"worlds": [dict(world=w, both_correct=1) for w in range(5)]} for f in FAMILIES}
    report = paired_worlds(a, b)
    assert all(v["ci"] == [100, 100] for v in report.values())
