import re

import pytest
from occ_distill.data.holdout_guard import digest
from occ_distill.data.loop_curriculum import example
from occ_distill.data.verify_curriculum import solve_math
from occ_distill.training.verified_actions import final_digits, false_equalities
from occ_distill.training.trace_consistency import inconsistent


def item(family, prompt):
    return dict(
        id=digest(prompt),
        prompt=prompt,
        target=solve_math(family, prompt),
        kind="math",
        family=family,
        split="policy",
    )


class Characters:
    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens
        return "".join(chr(t) for t in tokens if t)


def ratio():
    return item("ratio", "There are 70 beads. The ratio of blue to red is 4:3. How many are blue?")


def test_lucky_totals_in_short_solutions():
    task = ratio()
    sample = "Each part is 24. 70 − 24 − 24 = 16.\n#### 40"
    assert not false_equalities(sample)
    assert inconsistent(task, sample) == [
        ("quantity", "Each part is 24"),
        ("equation", "70 - 24 - 24 = 16"),
    ]
    drive = item("travel", "At 30 km/h for 4 hours, then 56 km/h for 6 hours. Has 25 km left.")
    assert drive["target"] == "481"
    assert inconsistent(drive, "Covered 180 + 316 km. Add 25 km. Total 481.\n#### 481") == [
        ("quantity", "Covered 180 + 316 km")
    ]
    assert not inconsistent(drive, "Covered 336 + 120 km. Add 25 km to get 481.\n#### 481")
    assert not inconsistent(task, "Each part is 10. $70 - 30 = 40$.\n#### 40")


def test_unknown_statements_are_not_negative_labels():
    for text in [
        "25/2=12.5",
        "2 * 3 = 6.01",
        "25/2=12",
        "9/0=12",
        "11/12=8/9",
        "No. 2 + 3 = 5 + 0.",
        "x*2+4=3",
        "If 14 / 2 = 9, then ...",
        "80-25=30+25=55",
        "4**90=2",
        "9//3=2",
        "3 + 4 ≈ 6",
        "Discount 19% = 23.45",
        "Round 14 / 3 = 5",
        "2=3?",
        "19+21=40\n#### 40\n3*9=5",
        "Each part is 10.5",
        "There are 712 items",
        "Cost: 1,000 + 2 = 1002",
        "1 / 0.1 = 10. Terms. 1 + 1 = 2.",
        "Each part is not 24.",
    ]:
        assert not inconsistent(ratio(), text), text


def test_complete_calculations_within_paragraphs():
    s = r"Done. Change 4 × 3 + 1 = 6. Calculation 2: $23 \div 1=4$; 9=2*(3+1)."
    assert len(inconsistent(ratio(), s)) == 3
    assert not inconsistent(ratio(), "Cost 4 * (2+1) = 12. Total 2 × 4 + 8 = 16 dollars.")


def test_all_generated_solutions_and_mutations():
    tested = set()
    for i in range(600):
        r = example("policy", "math", i % 12, 8325 + i // 12)
        tested.add(r["family"])
        assert not inconsistent(r, r["solution"]), r
        trace = r["solution"].split("####")[0]
        fail = trace + " Next. 13*3+7=9999.\n#### " + r["target"]
        assert inconsistent(r, fail) == [("equation", "13*3+7=9999")]
    assert len(tested) == 12


@pytest.mark.parametrize(
    "key,value",
    [
        ("split", "policy_dev"),
        ("target", "39"),
        ("id", "bad"),
        ("kind", "lookup"),
        ("family", "exchange"),
    ],
)
def test_guard_excludes_every_other_split(key, value):
    with pytest.raises(ValueError):
        inconsistent({**ratio(), key: value}, "1+1=4")


def test_consistency_cannot_create_a_new_negative():
    t = ratio()
    texts = ["Each part is 24. 70 − 24 − 24 = 16.\n#### 40", "#### 30"]
    ids = [list(map(ord, x)) for x in texts]
    data = dict(
        id=t["id"],
        prompt_ids=[1],
        temperature=0.8,
        completion_ids=ids,
        prefix="",
        responses=texts,
        rollout_logprobs=[[-1.0] * len(seq) for seq in ids],
        score=[1.0, 0.0],
    )
    assert final_digits(t, data, Characters())[0] is not None
    assert final_digits(t, data, Characters(), guard="clauses") == (None, 1)
    with pytest.raises(ValueError):
        final_digits(t, data, Characters(), guard="ignore")


@pytest.mark.parametrize(
    "family,text",
    [
        ("pack", "There are 999999 items."),
        ("rate", "Their rates are 137 and 233 per minute."),
        ("reverse_amount", "Restore 999999 and undo the delivery."),
        ("fraction_left", "Donated 999999."),
        ("target_average", "Need 999999 total. Subtract 99999 to get 12345."),
        ("elapsed", "Elapsed 999999 - 1 = 999998 minutes."),
        ("travel", "Add 99999 km to get 999999."),
        ("ratio", "Each part is 999999 / 1 = 999999."),
    ],
)
def test_typed_fields_are_tied_to_question(family, text):
    q = next(
        r for r in [example("policy", "math", i, 954) for i in range(12)] if r["family"] == family
    )
    assert {k for k, _ in inconsistent(q, text)} == {"quantity"}
    assert re.search(r"\d", q["prompt"])
    assert inconsistent(dict(q, solution="untrusted"), text) == inconsistent(q, text)
