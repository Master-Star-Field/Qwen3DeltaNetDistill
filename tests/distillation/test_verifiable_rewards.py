from occ_distill.training.verifiable_rewards import (
    math_reward,
    retrieval_reward,
    identifier_diagnostics,
)


def test_math_requires_single_final_answer():
    assert math_reward("Calculated value.\n#### 0.25", "1/4") == 1
    assert math_reward("Calculated 29.\n#### 28", "29") == 0
    assert math_reward("#### 28\n#### 29", "29") == 0
    assert math_reward("#### 1/0", "29") == 0
    assert math_reward("#### 1,200", "1200") == 1


def test_retrieval_counts_missing_extra_and_duplicate_items():
    assert retrieval_reward("#### B,A", ["A", "B"]) == (1, True)
    assert retrieval_reward("#### B,A", ["A", "B"], ordered=True) == (0, False)
    assert retrieval_reward("#### A,A", ["A", "B"]) == (0.5, False)
    assert retrieval_reward("#### A,B,C,D", ["A", "B"]) == (2 / 3, False)
    assert retrieval_reward("#### A", ["A", "B"]) == (2 / 3, False)


def test_retrieval_content_and_format_are_distinct():
    targets = ["12345678", "23456789"]
    answer = "Pallet 12345678 at bay 12345; 12345678; 87654321."
    assert retrieval_reward(answer, targets) == (0, False)
    assert identifier_diagnostics(answer, targets) == {
        "recall": 0.5,
        "extra": 1,
        "repeated": 1,
        "complete": False,
    }
    assert retrieval_reward("####\n12345678, 23456789", targets) == (1, True)
    assert math_reward("####\n28", "28") == 1
