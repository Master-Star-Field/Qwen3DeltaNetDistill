"""Offline support checks with explicit subset enumeration."""

import itertools
from statistics import mean

import pytest
from occ_distill.evaluation.policy_support import pass_at_k, paired_support, summarize_prompt


def row(label, answers, draws=(20, 21, 22, 23)):
    return dict(
        id=label,
        prompt_ids=[1, 2],
        seed=3821,
        prefix="",
        max_new=256,
        kind="math",
        family="held",
        temperature=0.8,
        completion_ids=[[d, 2] for d in draws],
        responses=[str(d) for d in draws],
        exact=list(map(bool, answers)),
        format_valid=[True] * 4,
        truncated=[False] * 4,
    )


def test_every_subsample_of_observed_draws():
    for mask in itertools.product((0, 1), repeat=5):
        for k in range(1, 6):
            expected = mean(any(v) for v in itertools.combinations(mask, k))
            assert pass_at_k(5, sum(mask), k) == pytest.approx(expected)
    for count in (0, -1, 6, True):
        with pytest.raises(ValueError):
            pass_at_k(5, 3, count)


def test_conditional_opening_and_censored_credit():
    r = row("a", [0, 0, 1, 0], (20, 20, 20, 21))
    r["truncated"][2] = True
    report = summarize_prompt(r)
    assert report["pass_1"] == 0.25 and report["pass_4"] == 1
    assert report["coverage"] == 1 and report["finished_coverage"] == 0
    assert report["first_match"] == 0.5
    assert report["distinct"] == 0.5
    for new in [dict(prefix="####"), dict(exact=[0, 1, 0, 1]), dict(format_valid=[False] * 4)]:
        with pytest.raises(ValueError):
            summarize_prompt(r | new)


def test_accuracy_improvement_can_mask_reduced_coverage():
    before = [row("a", [1, 0, 0, 0]), row("b", [0, 1, 0, 0])]
    after = [row("a", [1, 1, 1, 1]), row("b", [0, 0, 0, 0])]
    result = paired_support(before, after, draws=500)
    assert result["metrics"]["pass_1"]["pp"] == 25
    assert result["metrics"]["coverage"]["pp"] == -50
    assert result["lost"] == 1 and result["gained"] == 0 and result["both"] == 1
    assert result["metrics"]["coverage"]["interval"] == [-100.0, 0.0]
    for changed in [after[::-1], after[:1], [after[0] | dict(seed=42), after[1]]]:
        with pytest.raises(ValueError):
            paired_support(before, changed)
    with pytest.raises(ValueError):
        paired_support(before + before, after + after)
