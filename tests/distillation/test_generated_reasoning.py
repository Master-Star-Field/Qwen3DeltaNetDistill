import re
from types import SimpleNamespace

import pytest
from occ_distill.data.diagnostic_pairs import paired_prompts
from occ_distill.evaluation.response_readout import (
    read_open,
    summarize,
    read_choice,
    without_options,
)
from occ_distill.evaluation.generated_reasoning import generate, prefix_ids


def test_open_questions_use_no_choices_and_no_hidden_targets():
    questions = list(paired_prompts(5042, 64))
    opened = without_options(questions)
    assert len(opened) == 768 and len({t["id"] for t in opened}) == 768
    for task in opened:
        text = task["prompt"]
        assert "\nA)" not in text and "\nB)" not in text
        assert text.endswith(("Yes or No.", "a single integer."))
        if task["kind"] in ("arithmetic", "narrative"):
            count, price, aside = map(int, re.findall(r"\d+", text))
            assert task["expected"] == str(count * price - aside)
        elif task["kind"] in ("one_fact", "many_facts"):
            facts = dict(re.findall(r"Cabinet (\d+) bears seal (\d+)\.", text))
            assert facts[re.search(r"belongs to cabinet (\d+)", text)[1]] == task["expected"]
        else:
            lid = re.search(r"inventory is (\w+)\.", text)[1]
            colors = re.findall(r"Crate \d+ is (\w+)\.", text)
            assert len(colors) == 5
            assert task["expected"] == ("Yes" if all(c == lid for c in colors) else "No")
    with pytest.raises(ValueError):
        without_options(questions[1:])
    questions[1]["target"] = "A"
    with pytest.raises(ValueError):
        without_options(questions)


@pytest.mark.parametrize(
    "text,exact,decision",
    [
        ("A", True, "A"),
        ("**A**", False, "A"),
        ("(A)", False, "A"),
        ("To work it out, ...\nThe correct answer is A.", False, "A"),
        ("I think there is a way", False, None),
        ("It is not A.", False, None),
        ("Option A or option B", False, None),
        ("A) 38", False, "A"),
        ("Final answer: 42.", False, "B"),
        ("A) 42", False, None),
        ("The answer is not B", False, None),
        ("A) 38\nB) 42\nI'm not sure.", False, None),
        ("a", False, None),
        ("So, the correct answer is **B**.", False, "B"),
    ],
)
def test_unambiguous_decisions(text, exact, decision):
    task = dict(target="A", choices=["38", "42"])
    result = read_choice(task, text, False)
    assert result["exact"] == exact
    assert result["decision"] == decision
    assert result["recovered_correct"] == (decision == "A")
    assert result["conflict"] == (text == "A) 42")
    assert read_choice(task, text, True)["decision"] is None


def test_open_readout_rejects_truncation_and_spurious_numbers():
    task = dict(kind="arithmetic", expected="37")
    assert read_open(task, "1+5=7\nFinal answer: 37", False)["conflict"]
    assert not read_open(task, "5*25=1", True)["conflict"]
    assert not read_open(task, "some other number is 37", False)["recovered"]
    assert not read_open(task, "Final answer: 37", True)["recovered"]
    assert not read_open(task, "Final answer: Yes", False)["valid"]
    assert not read_open(task, "Final answer: 37.5", False)["recovered"]
    assert not read_open(task, "Final answer: 37.", False)["valid"]
    assert read_open(task, "Final answer: 37.", False)["recovered_correct"]
    assert read_open(task, "Final answer: 37", False)["exact"]
    assert not read_open(task, "Final answer: 38", False)["exact"]
    claim = dict(kind="universal", expected="No")
    assert read_open(claim, "Final answer: No", False)["exact"]
    assert not read_open(claim, "I have no idea", False)["recovered"]


def test_prefix_is_answer_neutral_and_compositional():
    tok = SimpleNamespace(
        encode=lambda q, add_special_tokens: list(map(ord, q.replace(" A", "A").replace(" B", "B")))
    )
    prefix = "The correct option is"
    result, letters = prefix_ids(tok, [(0, [1, 2]), (1, [2, 3])], prefix)
    assert result[0][1][2:] == result[1][1][2:] == list(map(ord, prefix))
    assert letters == [65, 66]
    with pytest.raises(ValueError):
        prefix_ids(tok, [(0, [1])], "The correct option is A")


def test_generate_reaches_every_example_and_scores_by_world():
    class Model:
        def generate(self, prompts, cap, pad, eos, graph):
            assert graph and len({len(v) for v in prompts}) == 1
            return [[p[0], 99] for p in prompts]

    tok = SimpleNamespace(
        eos_token_id=99, pad_token_id=0, decode=lambda seq, skip_special_tokens: chr(seq[0])
    )
    rows = list(paired_prompts(5042, 2))
    collection = [(i, [ord(row["target"])] + [0] * (i % 3)) for i, row in enumerate(rows)]
    encoded = sorted(collection, key=lambda e: len(e[1]))
    got = generate(Model(), tok, rows, encoded, 4, 10, choice=True)
    assert len(got) == len(rows)
    assert all(r["exact"] and not r["truncated"] for r in got)
    assert all(m["both_robust"] == 1 for m in summarize(got, choice=True).values())
    with pytest.raises(ValueError):
        generate(Model(), tok, rows, encoded[:-1], 4, 10, choice=True)
    with pytest.raises(ValueError):
        summarize(got[1:], choice=True)
