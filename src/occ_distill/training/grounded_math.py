"""Conservative process credit for synthetic policy prompts with no correct outcomes.

A valid comparison requires two sampled continuations of the same training prompt
that evaluate the same task-relevant operation differently. Grade the result
tokens of that calculation only. Arbitrary equations, labels from evaluation
splits, and text after the calculation are never eligible for process credit.
"""

import re
from collections import defaultdict
from dataclasses import dataclass

from occ_distill.data.holdout_guard import digest
from occ_distill.data.verify_curriculum import solve_math

# One plain integer operation on a line. No suffix of a longer expression,
# rounding, decimal numbers, percentages, variable substitutions or chains.
_FIRST = re.compile(
    r"(?:[A-Za-z][A-Za-z ':\-]{0,80}[ :])?"
    r"(?P<a>[1-9][0-9]{0,5}|0)[ \t]*(?P<op>[+*/×÷−-])[ \t]*"
    r"(?P<b>[1-9][0-9]{0,5}|0)[ \t]*=[ \t]*"
    r"(?P<value>0|[1-9][0-9]{0,8})"
    r"(?:[ \t]+[A-Za-z]{1,20})?[.]?[ \t]*"
)
_SIGNS = {"×": "*", "÷": "/", "−": "-"}


@dataclass(frozen=True)
class Calculation:
    operation: tuple[str, int, int]
    expected: int
    stated: int
    start: int
    end: int

    @property
    def correct(self):
        return self.expected == self.stated


def operation_key(op, a, b):
    op = _SIGNS.get(op, op)
    if op in ("*", "+") and a > b:
        a, b = b, a
    return op, a, b


def relevant_operations(task):
    """Whitelist elementary subgoals inferred from the question alone.

    This concerns the 12 procedural policy families. The four unseen families
    and all development records are deliberately excluded from optimizer use.
    """
    if task["kind"] != "math" or task["split"] != "policy":
        raise ValueError("Only training-side procedural math is allowed")
    prompt, family = task["prompt"], task["family"]
    if digest(prompt) != task["id"] or solve_math(family, prompt) != task["target"]:
        raise ValueError("Unverified synthetic prompt")
    numbers = list(map(int, re.findall(r"\d+", prompt)))
    if family in ("balance", "pack"):
        a, b, *_ = numbers
        keys = [("*", a, b)]
    elif family == "rate":
        count, minutes, other, period, _ = numbers
        keys = [("/", count, minutes), ("/", other, period)]
    elif family == "reverse_amount":
        _, _, groups, size = numbers
        keys = [("*", groups, size)]
    elif family == "fraction_left":
        total, top, bottom, _ = numbers
        keys = [("/", total, bottom), ("*", total, top), ("-", bottom, top)]
    elif family == "discount":
        _, price, pct, _ = numbers
        keys = [("-", 100, pct), ("*", price, pct)]
    elif family == "travel":
        speed, duration, speed2, duration2, _ = numbers
        keys = [("*", speed, duration), ("*", speed2, duration2)]
    elif family == "target_average":
        a, b, c, avg = numbers
        keys = [("*", 4, avg), ("+", a, b), ("+", a, c), ("+", b, c)]
    elif family == "ratio":
        _, a, b = numbers
        keys = [("+", a, b)]
    elif family == "elapsed":
        h1, _, h2, _, _ = numbers
        keys = [("*", h1, 60), ("*", h2, 60), ("-", h2, h1)]
    elif family == "change":
        _, count, cost, count2, cost2 = numbers
        keys = [("*", count, cost), ("*", count2, cost2)]
    elif family == "overlap":
        a, b, both, _ = numbers
        keys = [("+", a, b), ("-", a, both), ("-", b, both)]
    else:
        raise ValueError("Unsupported training family")
    expected = {}
    for op, a, b in keys:
        if op == "/" and (b == 0 or a % b):
            continue
        value = {"+": a + b, "-": a - b, "*": a * b, "/": a // max(1, b)}[op]
        if value < 0 or value == int(task["target"]):
            continue
        expected[operation_key(op, a, b)] = value
    return expected


def first_calculation(text, allowed):
    """Only the first explicit equality is eligible, even if a later one is simpler."""
    trace = text.partition("####")[0]
    offset = 0
    for line in trace.splitlines(keepends=True):
        if "=" in line:
            left = len(line) - len(line.lstrip(" \t"))
            match = _FIRST.fullmatch(line[left:].rstrip("\r\n"))
            if not match:
                return None
            key = operation_key(match["op"], int(match["a"]), int(match["b"]))
            if key not in allowed:
                return None
            return Calculation(
                key,
                allowed[key],
                int(match["value"]),
                offset + left + match.start("value"),
                offset + left + match.end("value"),
            )
        offset += len(line)
    return None


def result_span(tokenizer, ids, text, calc):
    """Locate the original sampled digit tokens without re-encoding model text."""

    def decode(parts):
        return tokenizer.decode(parts, skip_special_tokens=True)

    if decode(ids) != text:
        raise ValueError("Completion cannot be verified against sampled actions")
    positions = {}
    for i in range(len(ids) + 1):
        prefix = decode(ids[:i])
        size = len(prefix)
        if size in (calc.start, calc.end) and prefix == text[:size]:
            positions[size] = i
        if calc.end in positions:
            break
    if calc.start not in positions or calc.end not in positions:
        return None
    start, end = positions[calc.start], positions[calc.end]
    if start >= end or decode(ids[start:end]) != text[calc.start : calc.end]:
        return None
    # Reject invisible special actions inside a numeric result.
    if any(
        not decode([token]).isascii() or not decode([token]).isdigit() for token in ids[start:end]
    ):
        return None
    return start, end


def fallback_record(task, record, tokenizer):
    """Return one alternative prefix-only update, or None to skip this group.

    Never override a discriminative outcome reward. Do not select on any part
    of the continuation beyond the formatted mathematical expression.
    """
    if task["id"] != record["id"] or task["split"] != "policy":
        raise ValueError("Process credit requires the matching training record")
    if task["kind"] != "math" or record["prefix"] or any(x != 0 for x in record["score"]):
        return None
    allowed = relevant_operations(task)
    by_key = defaultdict(list)
    for i, (ids, text, scores) in enumerate(
        zip(record["completion_ids"], record["responses"], record["rollout_logprobs"], strict=True)
    ):
        if len(ids) != len(scores):
            raise ValueError("Completion length mismatch")
        calc = first_calculation(text, allowed)
        if calc is None:
            continue
        span = result_span(tokenizer, ids, text, calc)
        if span is not None:
            by_key[calc.operation].append((i, *span, calc.correct))
    matches = [key for key, candidates in by_key.items() if len({x[-1] for x in candidates}) == 2]
    if not matches:
        return None
    key = min(matches, key=lambda k: (-len(by_key[k]), k))
    eligible = by_key[key]
    return {
        "id": record["id"],
        "prompt_ids": record["prompt_ids"],
        "temperature": record["temperature"],
        "completion_ids": [record["completion_ids"][i][:end] for i, _, end, _ in eligible],
        "rollout_logprobs": [record["rollout_logprobs"][i][:end] for i, _, end, _ in eligible],
        "score": [float(ok) for _, _, _, ok in eligible],
        "credit_start": [start for _, start, _, _ in eligible],
        "indices": [i for i, _, _, _ in eligible],
        "operation": list(key),
    }
