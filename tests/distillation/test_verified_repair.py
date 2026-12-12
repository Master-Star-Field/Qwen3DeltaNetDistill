import pytest
from occ_distill.data.holdout_guard import digest
from occ_distill.data.verify_curriculum import solve_math
from occ_distill.training.verified_repair import locate, evaluate


class Characters:
    def decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens
        return "".join(chr(t) for t in tokens)

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))


def task():
    prompt = "There are 70 beads. The ratio of blue to red is 4:3. How many are blue?"
    return dict(
        prompt=prompt,
        id=digest(prompt),
        kind="math",
        family="ratio",
        split="policy",
        target=solve_math("ratio", prompt),
    )


def point(text, question=None, tok=None):
    return locate(question or task(), list(map(ord, text)), tok or Characters())


@pytest.mark.parametrize(
    "expr,val",
    [
        (r"70 \times 4 / (4+3)", "40"),
        ("70×4÷7", "40"),
        (r"(\$10 * 4)", "40"),
        ("(70 / 7) * 4 − 1", "39"),
        ("4/3*30", "40"),
    ],
)
def test_exact(expr, val):
    assert evaluate(expr)[1] == val


@pytest.mark.parametrize(
    "expr",
    [
        "40",
        "40 + (1/3)",
        "2 ** 3",
        "4 // 2",
        "1e2 + 0",
        "0x4+5",
        "7/0",
        "40 * 10%",
        "5 * 8.0",
        "10 + 3 - -4",
        "X + 40",
        "3+2=5",
        "4 * 010",
        "4+4; 4+4",
        "(",
        "1+" * 90 + "1",
        "1+9999999999",
        "2=(5)",
        "1 + [3]",
    ],
)
def test_scope(expr):
    assert evaluate(expr) is None


@pytest.mark.parametrize(
    "expr",
    [
        "40",
        "Total 2 * 20 = 45 approx",
        "This says 70 * 4/7 = 45",
        r"2 + $70 * 4/7 = 45$",
        r"2*$70 * 4/7 = 45$",
        r"x$70*4/7=45$",
        r"3:10 * 4 = 45",
        "5 * 9 = 45",
        "4 * 10 = 42",
        "2 * 20 = 45 = 45",
        "40/1=45 if the value is 45",
        "$40 + 0 = 45$ and 3",
        "#### 1\n40+0=45",
    ],
)
def test_unverified_or_ambiguous(expr):
    assert point(expr + "\n#### 45") is None


def test_digit_of_student_not_forced_suffix():
    text = "First, calculate. Amount: $70 \\times 4 / (3 + 4) = 45$.  \n#### 45"
    repair = point(text)
    assert repair.reason == "equation"
    assert repair.position == text.index("45") + 1 and chr(repair.correct) == "0"
    assert chr(repair.wrong) == "5"
    text = "Total: (70 * 4) / 7\n#### 45"
    assert point(text).position == len(text) - 1
    assert point(text).reason == "readout"
    good = "Total: 10 * 4 = 40.\n#### 40"
    assert point(good) is None
    assert point(good[:-2] + "43").reason == "readout"
    assert point(good[:-1]) is None


@pytest.mark.parametrize(
    "change",
    [
        {"split": "policy_dev"},
        {"split": "validation"},
        {"target": "45"},
        {"kind": "sequence"},
        {"id": "unknown"},
        {"family": "other"},
    ],
)
def test_forbid_wrong_task(change):
    with pytest.raises(ValueError):
        point("Total: 4 * 10 = 45.\n#### 45", question=dict(task(), **change))
