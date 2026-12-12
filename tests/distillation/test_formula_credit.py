import json
from pathlib import Path

import pytest
from occ_distill.data.holdout_guard import digest
from occ_distill.data.loop_curriculum import MATH_SPECS, example
from occ_distill.training.formula_credit import (
    check,
    parse,
    credit,
    extract,
    operands,
    question,
    verifier_bank,
)
from occ_distill.training.formula_rollout import inspect, prepare, metadata, replay_file

PROGRAMS = {
    "balance": "A*B+C-D",
    "pack": "A*B%C",
    "rate": "(A/B+C/D)*E",
    "reverse_amount": "A+C*D-B",
    "fraction_left": "A-A*B/C-D",
    "discount": "A*B*(100-C)/100+D",
    "travel": "A*B+C*D+E",
    "target_average": "4*D-(A+B+C)",
    "ratio": "A*B/(B+C)",
    "elapsed": "(C-A)*60+D-B-E",
    "change": "A-B*C-D*E",
    "overlap": "A+B-C+D",
}


class Text:
    eos_token_id = 1
    pad_token_id = 0

    def encode(self, txt, **kw):
        return list(map(ord, txt))

    def decode(self, ids, **kw):
        return "".join(chr(i) for i in ids if i > 1)

    def apply_chat_template(self, messages, **kwargs):
        assert (
            len(messages) == 1 and messages[0]["role"] == "user" and not kwargs["enable_thinking"]
        )
        return self.encode("Q\n" + messages[0]["content"] + "\nA\n")


@pytest.fixture(scope="module")
def bank():
    items = []
    for family in range(12):
        seen = set()
        for i in range(100):
            row = example("policy", "math", 16 * i + family, 7441)
            key = operands(row)
            if key not in seen:
                items.append(row)
                seen.add(key)
            if len(seen) == 16:
                break
    return items, verifier_bank(items)


def test_all_training_solvers_are_equivalent_in_all_worlds(bank):
    rows, b = bank
    assert len(rows) == 192
    for task in rows:
        expression = PROGRAMS[task["family"]]
        assert check(expression, task, b) == dict(hit=True, passed=16, all=True)
        assert not check(expression + " + 1", task, b)["hit"]
        assert check("A / (A - A)", task, b) is None
        assert check("1 + 1", task, b) is None
    target = next(
        t
        for t in rows
        if t["family"] == "pack" and operands(t)[0] * operands(t)[1] % operands(t)[2] == 0
    )
    luck = check("A-A", target, b)
    assert luck["hit"] and not luck["all"] and luck["passed"] < 16
    for split in ("train", "validation", "policy_dev"):
        with pytest.raises(ValueError):
            question({**target, "split": split})
        with pytest.raises(ValueError):
            verifier_bank(rows + [example(split, "math", 0, 2)])
    with pytest.raises(ValueError):
        verifier_bank(rows[:-1])
    with pytest.raises(ValueError):
        verifier_bank(rows + [rows[-1]])
    with pytest.raises(ValueError):
        check("A+B", {**target, "target": "57"}, b)


@pytest.mark.parametrize(
    "value",
    [
        "A**B",
        "A // B",
        "A + F",
        "A + (B",
        "A[0]",
        "A(B)",
        "A + 200",
        "A + B; C",
        "A + AB",
        "A / 0",
        "A + -B",
        "A or B",
        "(A+B).real",
        "A ^ B",
        "1.1 + A",
        "A" + "+B" * 100,
    ],
)
def test_untrusted_or_unbounded_expressions_never_run(value):
    assert parse(value, 5) is None


def examples(row, b):
    tok = Text()
    spec = {"tokens": 48, "temperature": 1.0}
    cfg = dict(
        formula=spec,
        seed=101,
        train_n=4,
        verified_final_digits=True,
        branch_tokens=0,
        marker_arm=False,
    )
    rec = metadata(tok, row, cfg, 2, b)
    expressions = [
        " A * B + C - D\nignored",
        " A * B + C + D",
        " not expression",
        "A * B + C - D = 7",
    ]
    seq = [tok.encode(x) + [1] for x in expressions]
    rec.update(
        completion_ids=seq, truncated=[False] * 4, rollout_logprobs=[[-0.1] * len(r) for r in seq]
    )
    return cfg, rec


def test_only_verified_formula_actions_are_credited(bank):
    rows, b = bank
    tok = Text()
    target = rows[0]
    cfg, rec = examples(target, b)
    group, items = inspect(tok, target, rec, cfg, 2, b)
    assert group["score"] == [1.0, 0.0, 1.0] and group["indices"] == [0, 1, 3]
    assert items[2] is None
    for ids, mask, probs in zip(
        group["completion_ids"], group["credit_mask"], group["rollout_logprobs"], strict=True
    ):
        assert len(ids) == len(mask) == len(probs)
        decision = tok.decode([x for x, m in zip(ids, mask, strict=True) if m])
        assert decision and all(t in "ABCD*+-" for t in decision)
        assert 1 not in ids
    for change in (
        dict(id="bad"),
        dict(prompt_ids=[3]),
        dict(seed=2),
        dict(bank="x"),
        dict(checks=[]),
    ):
        with pytest.raises(ValueError):
            inspect(tok, target, rec | change, cfg, 2, b)
    altered = dict(rec, truncated=[True] * 4)
    with pytest.raises(ValueError):
        inspect(tok, target, altered, cfg, 2, b)
    wrong = dict(rec, rollout_logprobs=rec["rollout_logprobs"][:-1])
    with pytest.raises(ValueError):
        credit(target, wrong, tok, b)
    assert extract(tok.encode(" A+B "), tok, True) is None
    assert extract(tok.encode(" A+B\nrest"), tok, True)[0] == "A+B"
    assert extract([1] + tok.encode(" A+B"), tok, False) is None
    # A homogeneous group is a real abstention.
    seq = [tok.encode(" A*B+C-D") + [1]] * 4
    chosen, _ = inspect(
        tok,
        target,
        dict(rec, completion_ids=seq, rollout_logprobs=[[-0.1] * len(s) for s in seq]),
        cfg,
        2,
        b,
    )
    assert chosen is None


def test_plan_pin_and_fail_closed_replay(tmp_path, bank):
    rows, b = bank
    cfg, _ = examples(rows[0], b)
    plan = [(t, "") for t in rows[::4]]
    cfg["formula"].update(
        bank_sha256=digest(b), prompts_sha256=digest([(t["id"], question(t)) for t, _ in plan])
    )
    assert prepare(rows, plan, cfg) == b
    file = tmp_path / "programs.jsonl"
    with file.open("w") as f:
        for i, (task, _) in enumerate(plan, 1):
            _, rec = examples(task, b)
            rec.update(metadata(Text(), task, cfg, i, b))
            _, rec["checks"] = inspect(Text(), task, rec, cfg, i, b)
            f.write(json.dumps(rec) + "\n")
    used = replay_file(Text(), rows, plan, cfg, file)
    assert used[1][0] == 3
    with pytest.raises(ValueError):
        replay_file(Text(), rows, plan, dict(cfg, formula=None), file)
    with pytest.raises(ValueError):
        prepare(rows, plan[::-1], cfg)
    with pytest.raises(ValueError):
        prepare(rows, plan, dict(cfg, marker_arm=True))
    file.write_text("")
    with pytest.raises(ValueError):
        replay_file(Text(), rows, plan, cfg, file)


def test_frozen_intervention_does_not_change_base_plan():
    folder = Path(__file__).resolve().parents[2] / "configs/distillation"

    def read(p):
        return json.loads((folder / (p + ".json")).read_text())

    assert {k: v for k, v in read("loop_formula").items() if k != "formula"} == read("loop_grpo")
    assert set(PROGRAMS) == set(MATH_SPECS[:12])
