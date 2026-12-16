"""Verifiable rewards for the OCC math and ordered/unordered retrieval pilots."""

import re
from fractions import Fraction
from collections import Counter

_NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+|/\d+)?")
_IDENTIFIER = re.compile(r"[A-Za-z0-9_-]+")


def final_answer(text):
    """Read one final answer on the marker line or the line immediately after it."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or text.count("####") != 1:
        return None
    if lines[-1].startswith("#### "):
        return lines[-1][5:].strip()
    if len(lines) > 1 and lines[-2] == "####":
        return lines[-1]
    return None


def numeric(text):
    if not text or len(text) > 128 or not _NUMBER.fullmatch(text):
        return None
    try:
        return Fraction(text.replace(",", ""))
    except ZeroDivisionError:
        return None


def math_reward(text, target):
    expected = numeric(target)
    if expected is None:
        raise ValueError(f"Invalid math target: {target!r}")
    return float(numeric(final_answer(text)) == expected)


def retrieval_reward(text, targets, *, ordered=False):
    """Return partial credit and exact match for a list of opaque identifiers."""
    if not targets or any(not _IDENTIFIER.fullmatch(item) for item in targets):
        raise ValueError("Invalid retrieval targets")
    answer = final_answer(text)
    if answer is None:
        return 0.0, False
    predicted = [item.strip() for item in answer.split(",")]
    if any(not _IDENTIFIER.fullmatch(item) for item in predicted):
        return 0.0, False
    if ordered:
        overlap = sum(x == y for x, y in zip(predicted, targets, strict=False))
        return 2 * overlap / (len(predicted) + len(targets)), predicted == list(targets)
    actual, expected = Counter(predicted), Counter(targets)
    overlap = sum((actual & expected).values())
    return 2 * overlap / (len(predicted) + len(targets)), actual == expected


def identifier_diagnostics(text, targets):
    """Measure content in synthetic retrieval responses independently of format."""
    if not targets or any(re.fullmatch(r"[1-9]\d{7}", item) is None for item in targets):
        raise ValueError("Content diagnostics require the synthetic eight-digit targets")
    items = re.findall(r"(?<!\d)\d{8}(?!\d)", text)
    found, expected = set(items), set(targets)
    hits = len(found & expected)
    return {
        "recall": hits / len(expected),
        "extra": len(found - expected),
        "repeated": len(items) - len(found),
        "complete": found == expected,
    }
