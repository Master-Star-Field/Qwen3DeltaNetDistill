"""Training-only checks for explicit calculations and short procedural claims.

The rules never award partial credit. They abstain on open-ended text, decimals,
rounding and unrecognised grammar. A clean record is not a certified proof.
"""

import re
import ast
from fractions import Fraction

from occ_distill.data.holdout_guard import digest
from occ_distill.data.loop_curriculum import MATH_SPECS
from occ_distill.data.verify_curriculum import solve_math

_NUM = r"(?:0|[1-9][0-9]{0,8})"
_SENTENCE = re.compile(r"(?:[;\n]|\.(?=\s|$))")
_EXPRESSION = re.compile(r"[0-9 +*/()=-]{3,110}")
_HEAD = re.compile(
    r"(?i)^(?:total|count|elapsed|cost|change|remaining|distance|balance|"
    r"each costs|each part is|calculation(?: [12])?|answer)\s*:?\s+"
)
_TAIL = re.compile(r"(?i)\s+(?:items?|km|minutes?|dollars?|points?|hours?|parcels?)$")


def _number(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return Fraction(node.value)
    if not isinstance(node, ast.BinOp):
        raise ValueError("Non-binary arithmetic")
    a, b = _number(node.left), _number(node.right)
    if isinstance(node.op, ast.Add):
        return a + b
    if isinstance(node.op, ast.Sub):
        return a - b
    if isinstance(node.op, ast.Mult):
        return a * b
    if isinstance(node.op, ast.Div) and b:
        return a / b
    raise ValueError("Unsupported arithmetic")


def _equal(fragment):
    """Return None outside the narrow integer-equality grammar."""
    expr = _TAIL.sub("", _HEAD.sub("", fragment)).strip()
    if not _EXPRESSION.fullmatch(expr) or expr.count("=") != 1:
        return None
    if (
        "**" in expr
        or "//" in expr
        or len(re.findall(r"\d+", expr)) > 12
        or re.search(r"\d{10}", expr)
    ):
        return None
    try:
        # Limited ASCII input and whitelisted AST. No code evaluation.
        lhs, rhs = [_number(ast.parse(x.strip(), mode="eval").body) for x in expr.split("=")]
    except (ValueError, SyntaxError):
        return None
    if lhs.denominator != 1 or rhs.denominator != 1:
        return None
    return lhs == rhs


def _claim(family, numbers, s):
    """Check only statements whose roles are fixed by these training schemas."""

    def chosen(pattern):
        found = re.fullmatch(pattern.replace("#", f"({_NUM})"), s, flags=re.IGNORECASE)
        return tuple(map(int, found.groups())) if found else None

    if family == "travel":
        speed, t, speed2, t2, rest = numbers
        if z := chosen(r"Covered # \+ # km"):
            return sum(z) == speed * t + speed2 * t2
        if z := chosen("Add # km to get #"):
            return z == (rest, speed * t + speed2 * t2 + rest)
    if family == "ratio":
        total, blue, red = numbers
        if z := chosen("Each part is #"):
            return z[0] * (red + blue) == total
        if z := chosen("Each part is # / # = #"):
            return z[-1] * (red + blue) == total
    if family == "pack" and (z := chosen("There are # items")):
        return z[0] == numbers[0] * numbers[1]
    if family == "rate" and (z := chosen("Their rates are # and # per minute")):
        a, t, b, u, _ = numbers
        return sorted(z) == sorted([Fraction(a, t), Fraction(b, u)])
    if family == "reverse_amount" and (z := chosen("Restore # and undo the delivery")):
        return z[0] == numbers[-2] * numbers[-1]
    if family == "fraction_left" and (z := chosen("Donated #")):
        return z[0] * numbers[2] == numbers[0] * numbers[1]
    if family == "target_average":
        a, b, c, m = numbers
        if z := chosen("Need # total"):
            return z[0] == 4 * m
        if z := chosen("Subtract # to get #"):
            return z == (a + b + c, 4 * m - a - b - c)
    if family == "elapsed" and (z := chosen("Elapsed # - # = # minutes")):
        h, m, end_h, end_m, _ = numbers
        return z[-1] == 60 * (end_h - h) + end_m - m
    return None


def inconsistent(task, text):
    """Return concrete reasons for dropping a lucky success from policy updates."""
    if (
        task.get("split") != "policy"
        or task.get("kind") != "math"
        or task.get("family") not in MATH_SPECS[:12]
    ):
        raise ValueError("Only verified math training examples are eligible")
    prompt, family = task["prompt"], task["family"]
    if task["id"] != digest(prompt) or task["target"] != solve_math(family, prompt):
        raise ValueError("Unverified synthetic prompt")
    numbers = list(map(int, re.findall(r"\d+", prompt)))
    source = text.split("####", 1)[0]
    source = (
        source.replace("×", "*")
        .replace("−", "-")
        .replace("÷", "/")
        .replace(r"\times", "*")
        .replace(r"\cdot", "*")
        .replace(r"\div", "/")
        .replace("$", "")
    )
    issues = []
    for fragment in _SENTENCE.split(source):
        statement = " ".join(fragment.split())
        if not statement or len(statement) > 140:
            continue
        if _equal(statement) is False:
            issues.append(("equation", statement))
        elif _claim(family, numbers, statement) is False:
            issues.append(("quantity", statement))
    return issues
