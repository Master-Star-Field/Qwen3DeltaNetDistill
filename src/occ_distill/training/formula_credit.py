"""Verify short symbolic plans on independent substitutions from the training split.

The sampler sees one task with variable names assigned to its ordered quantities.
The hidden substitutions are never added to its context. No expression is executed.
Invalid syntax abstains. An optimizer step needs both correct and incorrect plans.
"""

import re
import ast
import math
from fractions import Fraction
from collections import defaultdict

from occ_distill.data.holdout_guard import digest
from occ_distill.data.loop_curriculum import MATH_SPECS
from occ_distill.data.verify_curriculum import solve_math

LETTERS = "ABCDE"
CONSTANTS = {1, 4, 60, 100}
SYNTAX = re.compile(r"[-+*/%() 0-9A-E]{1,110}")
TERMINAL = "Use at most two short calculations. End with #### and the number."


def operands(task):
    if (
        task["kind"] != "math"
        or task["split"] != "policy"
        or task["family"] not in MATH_SPECS[:12]
        or task["id"] != digest(task["prompt"])
    ):
        raise ValueError("Formula supervision requires a sealed policy training question")
    head, text, tail = task["prompt"].splitlines()
    if (
        head != "The evening journal."
        or tail != TERMINAL
        or solve_math(task["family"], task["prompt"]) != task["target"]
    ):
        raise ValueError("Unverified arithmetic inputs")
    values = tuple(map(int, re.findall(r"\d+", text)))
    if not 3 <= len(values) <= len(LETTERS) or max(values) >= 100000:
        raise ValueError("Invalid input shape")
    return values


def verifier_bank(tasks):
    """The pinned 192 arithmetic policy inputs are a disjoint source of substitutions."""
    result = defaultdict(list)
    seen = set()
    for task in tasks:
        if task["split"] != "policy":
            raise ValueError("Held-out question in substitution pool")
        if task["kind"] != "math":
            continue
        vector = operands(task)
        if task["id"] in seen:
            raise ValueError("Repeated substitution")
        seen.add(task["id"])
        result[task["family"]].append((task["id"], vector, int(task["target"])))
    if set(result) != set(MATH_SPECS[:12]):
        raise ValueError("Incomplete mathematical coverage")
    for rows in result.values():
        if (
            len(rows) != 16
            or len({len(v) for _, v, _ in rows}) != 1
            or len({v for _, v, _ in rows}) != 16
            or len({n for _, _, n in rows}) < 2
        ):
            raise ValueError("Uninformative substitution pool")
        rows.sort()
    return dict(result)


def question(task):
    numbers = operands(task)
    assignments = ", ".join(f"{letter}={x}" for letter, x in zip(LETTERS, numbers, strict=False))
    text = task["prompt"].rsplit("\n", 1)[0]
    return (
        text + "\nWrite a single arithmetic expression for the requested quantity. "
        f"In the order that numbers appear, use {assignments}. "
        "Use the uppercase letters, not their numerical values. You may use +, -, *, /, "
        "% (remainder), parentheses and the constants 1, 4, 60 or 100. "
        "Write only the expression, with no numerical result."
    )


def parse(text, width):
    """A bounded integer/rational DSL. Python's AST is used only as a syntax tree."""
    if (
        not SYNTAX.fullmatch(text)
        or "**" in text
        or "//" in text
        or text.count("(") > 12
        or not 1 <= width <= len(LETTERS)
    ):
        return None
    try:
        # Whitelisted surface characters already exclude calls to named APIs,
        # literals with delimiters, attribute access, and all non-ASCII input.
        body = ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError):
        return None
    if not isinstance(body, ast.BinOp) or len(list(ast.walk(body))) > 58:
        return None
    for node in ast.walk(body):
        if isinstance(node, ast.Name):
            if node.id not in set(LETTERS[:width]):
                return None
        elif isinstance(node, ast.Constant):
            if type(node.value) is not int or node.value not in CONSTANTS:
                return None
        elif not isinstance(
            node, (ast.BinOp, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod)
        ):
            return None
    return body


def calculate(node, numbers):
    if isinstance(node, ast.Name):
        return Fraction(numbers[LETTERS.index(node.id)])
    if isinstance(node, ast.Constant):
        return Fraction(node.value)
    left = calculate(node.left, numbers)
    right = calculate(node.right, numbers)
    if isinstance(node.op, ast.Add):
        value = left + right
    elif isinstance(node.op, ast.Sub):
        value = left - right
    elif isinstance(node.op, ast.Mult):
        value = left * right
    elif isinstance(node.op, ast.Div):
        value = left / right
    elif isinstance(node.op, ast.Mod):
        if left.denominator != 1 or right.denominator != 1 or left < 0 or right <= 0:
            raise ArithmeticError("Remainder on invalid operands")
        value = left % right
    else:
        raise ValueError("Unknown operator")
    if max(abs(value.numerator), value.denominator) > 10**12:
        raise ArithmeticError("Unbounded intermediate")
    return value


def check(text, task, bank):
    """Classify by exact answers in all 16 worlds. Do not rank invalid programs."""
    numbers = operands(task)
    pool = bank[task["family"]]
    if (task["id"], numbers, int(task["target"])) not in pool:
        raise ValueError("Mismatched verifier bank")
    body = parse(text, len(numbers))
    if body is None:
        return None
    try:
        trials = {i: calculate(body, v) == target for i, v, target in pool}
    except ArithmeticError:
        return None
    if len(trials) != 16:
        raise ValueError("Incomplete substitutions")
    used = {n.id for n in ast.walk(body) if isinstance(n, ast.Name)}
    if not used:
        return None
    # Agreement on this single task is insufficient evidence, and a spurious
    # match should never be reinforced, even for small integer remainders.
    return {"hit": trials[task["id"]], "passed": sum(trials.values()), "all": all(trials.values())}


def extract(ids, tokenizer, cut):
    """Select only complete expression actions, excluding EOS and trailing commentary."""
    text = tokenizer.decode(ids, skip_special_tokens=True)
    visible = text.lstrip(" \t\n")
    offset = len(text) - len(visible)
    line = visible.split("\n", 1)[0].split("=", 1)[0]
    if not line.strip() or (cut and line == visible):
        return None
    begin = offset
    end = offset + len(line)
    actions = []
    pieces = []
    pos = 0
    for i, token in enumerate(ids):
        piece = tokenizer.decode([token], skip_special_tokens=True)
        if not piece and pos < end:
            return None
        if pos < end and pos + len(piece) > begin:
            # Leading/trailing whitespace is allowed. A token containing a
            # second field would also update that field; reject the sample.
            if pos + len(piece) > end and piece[end - pos :].strip():
                return None
            if piece.strip():
                actions.append(i)
        pieces.append(piece)
        pos += len(piece)
        if pos >= end:
            break
    if not actions or "".join(pieces)[:end] != text[:end] or pos < end:
        return None
    return line.strip(), actions


def credit(task, record, tokenizer, bank):
    if record["id"] != task["id"] or record["bank"] != digest(bank[task["family"]]):
        raise ValueError("Unverified plan identity")
    selected = []
    details = []
    for i, (ids, scores, cut) in enumerate(
        zip(record["completion_ids"], record["rollout_logprobs"], record["truncated"], strict=True)
    ):
        if (
            not ids
            or len(ids) != len(scores)
            or any(not math.isfinite(x) or x > 1.0e-5 for x in scores)
        ):
            raise ValueError("Corrupt behavior distribution")
        item = extract(ids, tokenizer, cut)
        evaluation = check(item[0], task, bank) if item else None
        details.append(evaluation)
        if evaluation is not None:
            selected.append((i, item[1], int(evaluation["all"])))
    if len({score for _, _, score in selected}) != 2:
        return None, details
    entries = [record["completion_ids"][i][: actions[-1] + 1] for i, actions, _ in selected]
    # Remove common leading actions. Identical prefixes carry no evidence of
    # the decision separating positive and negative outcomes.
    common = 0
    for tokens in zip(*entries, strict=False):
        if len(set(tokens)) != 1:
            break
        common += 1
    masks = [
        [j in actions and j >= common for j in range(len(seq))]
        for seq, (_, actions, _) in zip(entries, selected, strict=True)
    ]
    if not all(any(row) for row in masks):
        # A shorter valid expression can be a prefix of a longer one. Never
        # remove one sign or assign credit to the stop token to compensate.
        return None, details
    sampled = dict(
        id=record["id"],
        prompt_ids=record["prompt_ids"],
        temperature=record["temperature"],
        completion_ids=entries,
        rollout_logprobs=[record["rollout_logprobs"][i][: a[-1] + 1] for i, a, _ in selected],
        indices=[i for i, _, _ in selected],
        credit_mask=masks,
        score=[float(v) for _, _, v in selected],
    )
    return sampled, details
