import pytest
from occ_distill.data.holdout_guard import digest
from occ_distill.data.loop_curriculum import example
from occ_distill.training.policy_probe import backprop_group
from occ_distill.training.grounded_math import (
    result_span,
    fallback_record,
    first_calculation,
    relevant_operations,
)
from occ_distill.training.verified_actions import (
    final_digits,
    branch_digits,
    branch_question,
    false_equalities,
)

import torch


class Characters:
    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens
        return "".join(chr(t) for t in tokens if t)


def problem():
    text = "Six boxes. 6 trays of 5 pins plus 2 loose pins. 4 were sold."
    return {
        "prompt": text,
        "id": digest(text),
        "family": "balance",
        "target": "28",
        "split": "policy",
        "kind": "math",
    }


def pack(*answers):
    sequences = [list(map(ord, s)) for s in answers]
    return {
        "id": problem()["id"],
        "temperature": 0.75,
        "prefix": "",
        "prompt_ids": [8, 5, 9],
        "responses": list(answers),
        "score": [0.0] * len(answers),
        "completion_ids": sequences,
        "rollout_logprobs": [[-0.6] * len(s) for s in sequences],
    }


def test_training_only_and_independent_anchor():
    for i in range(12):
        task = example("policy", "math", i, 993)
        original = relevant_operations(task)
        assert all(v >= 0 and v != int(task["target"]) for v in original.values())
        assert relevant_operations(dict(task, solution="Untrusted text")) == original
        with pytest.raises(ValueError):
            relevant_operations(dict(task, split="policy_dev"))
        with pytest.raises(ValueError):
            relevant_operations(dict(task, target="3000000"))
        with pytest.raises(ValueError):
            relevant_operations(dict(task, prompt="foo"))
    with pytest.raises(ValueError):
        relevant_operations(example("policy", "math", 14, 948))


def test_do_not_reward_a_lucky_final_number():
    text = "Check: $28 + 11 + 7 = 109$.\nRound four points = $167 - 109 = 30$.\n#### 78"
    assert false_equalities(text) == ["28 + 11 + 7 = 109", "167 - 109 = 30"]
    assert not false_equalities("4+3*2=10\n25/2=12\n9/0=12\n8+4=12.02\n2+3=5+1\nX*2+4=3\n#### 7")
    assert false_equalities("38 − 5 = 70.\n4 × 3 = 9") == ["38 - 5 = 70", "4 * 3 = 9"]
    record = pack("6 * 5 = 20\n#### 28", "#### 27", "#### 3\n#### 28")
    record["score"] = [1, 0, 0]
    verified, conflicts = final_digits(problem(), record, Characters())
    assert conflicts == 1 and verified is None
    with pytest.raises(ValueError):
        final_digits(dict(problem(), split="policy_dev"), record, Characters())
    with pytest.raises(ValueError):
        final_digits(problem(), dict(record, score=[1, 1, 1]), Characters())


def test_verified_final_numbers_have_no_credit_for_the_prefix():
    record = pack("6 * 5 = 30\n#### 28", "#### 29", "#### 30\n#### 21", "6*5=35\n#### 28")
    record["score"] = [1, 0, 0, 1]
    proposal, rejected = final_digits(problem(), record, Characters())
    assert rejected == 1 and proposal["indices"] == [0, 1] and proposal["score"] == [1, 0]
    selected = [
        Characters().decode(v[k:], True)
        for v, k in zip(proposal["completion_ids"], proposal["credit_start"], strict=True)
    ]
    assert selected == ["28", "29"]
    assert sum(map(len, selected)) == 4


def test_branch_never_supplies_the_subgoal_result_or_uses_eval_prompt():
    op, hint = branch_question(problem())
    assert op == ("*", 5, 6)
    assert hint.endswith("5 * 6 =") and "28" not in hint and "30" not in hint
    assert branch_question(dict(problem(), solution="#### 28")) == (op, hint)
    with pytest.raises(ValueError):
        branch_question(dict(problem(), split="policy_dev"))
    record = pack(" 30\n#### 100", " 33 pieces.\n#### 28", " 30.14", " 30 + 0", " 30")
    record.update(operation=list(op), hint=hint, truncated=[False, False, False, False, True])
    proposal = branch_digits(problem(), record, Characters())
    assert proposal["indices"] == [0, 1] and proposal["score"] == [1, 0]
    assert proposal["credit_start"] == [1, 1]
    assert proposal["completion_ids"] == [list(map(ord, " 30")), list(map(ord, " 33"))]
    assert sum(map(len, proposal["rollout_logprobs"])) == 6
    with pytest.raises(ValueError):
        branch_digits(problem(), dict(record, hint=hint + "30"), Characters())
    with pytest.raises(ValueError):
        branch_digits(problem(), dict(record, operation=["+", 5, 6]), Characters())


@pytest.mark.parametrize(
    "trace",
    [
        "6 + 5 = 11",
        "9 * 6 = 54",
        "1 + 6 * 5 = 30",
        "6 * 5 = 30 + 1",
        "0 = 0\n6 * 5 = 30",
        "6 * 5 = 30.1",
        "6 * 5 = 30%",
        "6 * 5 = 30 = 32",
        "6 * 5 = 3e1",
        "6 * 5 = 030",
        "6 * 5 = 3,000",
        "6 * 5 = __import__('os')",
        "#### 1\n6 * 5 = 30",
        "There is no equation.",
    ],
)
def test_reject_spurious_steps(trace):
    assert first_calculation(trace, relevant_operations(problem())) is None


def test_restrict_to_first_grounded_calculation():
    task = problem()
    text = "Step one\n  Total: 5 × 6 = 30 pins.\n6 * 5 = 25\n#### 7"
    result = first_calculation(text, relevant_operations(task))
    assert result.correct
    assert text[result.start : result.end] == "30"
    rec = pack(text, "6*5=35\n#### 3", "100+2=102", "#### 21")
    selected = fallback_record(task, rec, Characters())
    assert selected["operation"] == ["*", 5, 6]
    assert selected["indices"] == [0, 1]
    assert selected["score"] == [1, 0]
    for i, ids in enumerate(selected["completion_ids"]):
        assert ids == rec["completion_ids"][i][: len(ids)]
        assert ids[selected["credit_start"][i] :] == list(map(ord, ("30", "35")[i]))
    assert rec["score"] == [0] * 4
    assert fallback_record(task, dict(rec, prefix="####"), Characters()) is None
    assert fallback_record(task, dict(rec, score=[1.0, 0, 0, 0]), Characters()) is None
    assert fallback_record(task, pack(text, text), Characters()) is None
    with pytest.raises(ValueError):
        fallback_record(dict(task, split="policy_dev"), rec, Characters())


def test_exact_action_alignment():
    text = "6*5=30"
    result = first_calculation(text, relevant_operations(problem()))
    ids = list(map(ord, text))
    assert result_span(Characters(), ids, text, result) == (4, 6)
    assert result_span(Characters(), ids[:5] + [0] + ids[5:], text, result) is None
    with pytest.raises(ValueError):
        result_span(Characters(), ids[:-1], text, result)


def test_no_direct_advantage_on_prefix_or_wrong_tail():
    rec = pack("6*5=30\n#### 9", "6*5=31\n#### 9")
    group = fallback_record(problem(), rec, Characters())
    assert group
    student = torch.nn.Embedding(128, 1)
    reference = torch.nn.Embedding(128, 1)
    with torch.no_grad():
        student.weight.fill_(-0.6)
        reference.weight.fill_(-0.6)

    def scorer(model, prompt, completion, *, temperature, chunk):
        return model(completion).squeeze(-1)

    cfg = {"context_chunk": 8, "clip": 0.2, "kl_weight": 0.04}
    summary = backprop_group(student, reference, group, 0, cfg, scorer=scorer)
    assert reference.weight.grad is None
    assert summary["response_tokens"] == 4
    assert student.weight.grad[ord("0")] < 0
    assert student.weight.grad[ord("1")] > 0
    assert torch.count_nonzero(student.weight.grad) == 2
    for wrong in [[-1, 0], [1], [6, 0], [1, 2, 3]]:
        with pytest.raises(ValueError):
            backprop_group(
                student, reference, dict(group, credit_start=wrong), 0, cfg, scorer=scorer
            )
