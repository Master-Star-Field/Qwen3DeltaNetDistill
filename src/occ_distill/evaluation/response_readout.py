"""Separate mechanical compliance, a recoverable decision, and open arithmetic.

Use on fixed diagnostic tasks only. No heuristic result enters training, model
selection, or any of the seven benchmark scores.
"""

import re
from statistics import mean
from collections import Counter

from occ_distill.data.holdout_guard import digest


def value_of(task, letter):
    if letter not in ("A", "B"):
        raise ValueError("Invalid choice")
    return task["choices"][int(letter == "B")]


def without_options(rows):
    """Both option orders yield the same open question. Never duplicate that case."""
    out = {}
    seen = set()
    for r in rows:
        key = (r["world"], r["kind"], r["side"])
        if r["split"] != "diagnostic" or (*key, r["order"]) in seen:
            raise ValueError("Not a paired diagnostic")
        seen.add((*key, r["order"]))
        stem, sep, options = r["prompt"].rpartition("\nA) ")
        if (
            not stem
            or not sep
            or options
            != (
                r["choices"][0]
                + "\nB) "
                + r["choices"][1]
                + "\nReply only with the letter of the correct option."
            )
        ):
            raise ValueError("Unexpected response template")
        category = "Yes or No" if r["kind"].startswith("universal") else "a single integer"
        query = stem + (
            "\nExplain your reasoning briefly. End with a separate line starting with "
            "'Final answer:' followed only by " + category + "."
        )
        expected = value_of(r, r["target"])
        data = {
            "id": digest(query),
            "split": "diagnostic",
            "world": r["world"],
            "kind": r["kind"],
            "side": r["side"],
            "prompt": query,
            "expected": expected,
        }
        if key in out and out[key] != data:
            raise ValueError("Orders give inconsistent questions or answers")
        out[key] = data
    if len(seen) != 2 * len(out) or len({r["id"] for r in out.values()}) != len(out):
        raise ValueError("Missing or repeated open diagnostic")
    return list(out.values())


# Deliberately narrow final-line expressions. No scan for isolated 'a', an
# arbitrary number occurring in the text, or a label inside a negation.
_LETTER = re.compile(
    r"(?:(?i:(?:therefore|thus|so),?\s+))?"
    r"(?:(?i:(?:the\s+)?(?:(?:correct|final)\s+)?(?:answer|option|choice)"
    r"(?:\s+is\s*:?\s*|\s*[:=]\s*)))?"
    r"(?:(?i:option)\s+)?(?:\(([AB])\)|([AB])\)?)[.!]?"
)
_ANSWER = re.compile(
    r"(?:(?:the\s+)?(?:final\s+)?(?:answer|result)(?:\s+is\s*:?\s*|\s*[:=]\s*)|####\s*)?"
    r"(\d{1,8}|yes|no)[.!]?",
    re.IGNORECASE,
)
_STRICT = re.compile(r"Final answer:\s*(\d{1,8}|Yes|No)")
_VALUE_WITH_LABEL = re.compile(
    r"(?:(?i:(?:the )?(?:correct |final )?(?:answer|option|choice) (?:is )?))?"
    r"\(?([AB])\)?\s*[.)\-:]\s*(\d{1,8}|[Yy]es|[Nn]o)[.!]?"
)


def clean_lines(text):
    return [s.replace("**", "").strip() for s in text.strip().splitlines() if s.strip()]


def read_choice(task, text, truncated):
    """Use only the last complete line. Reject conflicting letter/value pairs."""
    lines = clean_lines(text)
    result = dict(
        valid=False,
        exact=False,
        recovered=False,
        recovered_correct=False,
        decision=None,
        conflict=False,
    )
    if not lines or truncated:
        return result
    valid = text.strip() in ("A", "B")
    final = lines[-1]
    direct = _LETTER.fullmatch(final)
    label = _VALUE_WITH_LABEL.fullmatch(final)
    value = _ANSWER.fullmatch(final)
    if direct:
        option = direct.group(1) or direct.group(2)
    elif label:
        option = label.group(1)
        if value_of(task, option).casefold() != label.group(2).casefold():
            result["conflict"] = True
            return result
    elif value:
        options = [v.casefold() for v in task["choices"]]
        answer = value.group(1).casefold()
        option = "AB"[options.index(answer)] if answer in options else None
    else:
        return result
    return dict(
        valid=valid,
        exact=valid and option == task["target"],
        recovered=option is not None,
        recovered_correct=option == task["target"],
        decision=option,
        conflict=False,
    )


def read_open(task, text, truncated):
    from occ_distill.training.verified_actions import false_equalities

    lines = clean_lines(text)
    complete = not truncated and bool(lines)
    strict = _STRICT.fullmatch(text.strip().splitlines()[-1].strip()) if complete else None
    relaxed = _ANSWER.fullmatch(lines[-1]) if complete else None
    answer = relaxed.group(1).casefold() if relaxed else None
    yes_no = task["kind"].startswith("universal")
    if answer and (answer.isdecimal() == yes_no):
        answer = None
    valid = bool(strict) and answer is not None
    correct = answer == task["expected"].casefold()
    # Do not turn a clipped '...=1' fragment into an arithmetic error.
    check = "\n".join(text.splitlines()[:-1]) if truncated else text
    contradiction = (
        bool(false_equalities(check)) if task["kind"] in ("arithmetic", "narrative") else False
    )
    return dict(
        valid=valid,
        exact=valid and correct,
        recovered=answer is not None,
        recovered_correct=correct,
        decision=answer,
        conflict=contradiction,
    )


def summarize(rows, *, choice):
    result = {}
    for family in sorted({r["kind"] for r in rows}):
        partition = [r for r in rows if r["kind"] == family]
        worlds = Counter(r["world"] for r in partition)
        if set(worlds.values()) != ({4} if choice else {2}):
            raise ValueError("Unpaired generated answers")
        measures = {
            key: mean(float(r[key]) for r in partition)
            for key in ("valid", "exact", "recovered", "recovered_correct", "truncated", "conflict")
        }
        good = Counter(r["world"] for r in partition if r["recovered_correct"])
        measures["both_robust"] = mean(float(good[w] == n) for w, n in worlds.items())
        measures["mean_tokens"] = mean(len(r["tokens"]) for r in partition)
        result[family] = measures
    return result
