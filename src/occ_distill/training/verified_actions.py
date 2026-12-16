"""Conservative action-level reward attribution on synthetic training examples.

Final-answer quality is always measured with the original verifier. These optional
training rules never turn an incomplete answer into a benchmark success.
"""

import re
from fractions import Fraction

from occ_distill.training.grounded_math import relevant_operations
from occ_distill.training.identifier_credit import token_ranges
from occ_distill.training.verifiable_rewards import math_reward, final_answer

# Use deliberately narrow syntax. Do not evaluate text as a program or infer
# grouping from incomplete formulae, chains, rounding, percents or verbal claims.
_NUM = r"(?:0|[1-9][0-9]{0,7})"
_PLAIN = re.compile(
    rf"(?P<lhs>{_NUM}(?:[ \t]*[+\-*/][ \t]*{_NUM}){{1,6}})[ \t]*=[ \t]*(?P<rhs>{_NUM})"
)
_RESULT = re.compile(r"[ \t]*(0|[1-9][0-9]{0,8})(?:[ \t]+[A-Za-z]{1,18})?\.?[ \t]*")


def false_equalities(text):
    """Report unambiguous integer contradictions. An empty list is not proof of correctness."""
    source = text.split("####", 1)[0].replace("$", "").replace("−", "-")
    source = (
        source.replace("×", "*").replace("÷", "/").replace(r"\times", "*").replace(r"\div", "/")
    )
    bad = []
    for line in source.splitlines():
        for match in _PLAIN.finditer(line):
            before, after = line[: match.start()].rstrip(), line[match.end() :].lstrip()
            # A label such as "Round four points =" is not part of the numeric expression.
            if (
                before
                and before[-1] not in ":>"
                and not re.fullmatch(r"[A-Za-z][A-Za-z ]{0,72}=", before)
            ):
                continue
            if after and not re.fullmatch(r"(?:[A-Za-z]{1,18})?[.!]?", after):
                continue
            tokens = re.findall(r"\d+|[-+*/]", match["lhs"])
            terms = [Fraction(tokens[0])]
            for op, value in zip(tokens[1::2], tokens[2::2], strict=True):
                x = int(value)
                if op in ("+", "-"):
                    terms.append(Fraction(x if op == "+" else -x))
                elif op == "*":
                    terms[-1] *= x
                elif x:
                    terms[-1] /= x
                else:
                    break
            else:
                value = sum(terms)
                if value.denominator == 1 and value != int(match["rhs"]):
                    bad.append(match[0])
    return bad


def digit_span(tokenizer, ids, text, start, end):
    spans = token_ranges(tokenizer, ids, text)
    chosen = [
        (i, piece)
        for i, a, b, piece in spans
        if start <= a < b <= end and piece.isascii() and piece.isdigit()
    ]
    if not chosen or "".join(t for _, t in chosen) != text[start:end]:
        return None
    lo, hi = chosen[0][0], chosen[-1][0] + 1
    if hi - lo != len(chosen):
        return None
    return lo, hi


def compare_digits(record, entries):
    """Retain the original behavior likelihoods only up to the verified span."""
    if len({s for _, _, _, s in entries}) != 2:
        return None
    return {
        "id": record["id"],
        "prompt_ids": record["prompt_ids"],
        "temperature": record["temperature"],
        "completion_ids": [record["completion_ids"][i][:end] for i, _, end, _ in entries],
        "rollout_logprobs": [record["rollout_logprobs"][i][:end] for i, _, end, _ in entries],
        "score": [float(s) for _, _, _, s in entries],
        "credit_start": [start for _, start, _, _ in entries],
        "indices": [i for i, _, _, _ in entries],
    }


def final_digits(task, record, tokenizer, *, guard="lines"):
    """Reject lucky positives with proven false equations. Never reward the unverified chain."""
    if task["kind"] != "math" or task["id"] != record["id"] or task["split"] != "policy":
        raise ValueError("Numeric action credit requires the matching training task")
    if guard not in ("lines", "clauses"):
        raise ValueError("Unknown calculation consistency rule")
    prefix = record["prefix"]
    if prefix not in ("", "####"):
        raise ValueError("Unexpected answer prefix")
    entries = []
    conflicts = 0
    for i, (ids, text, score, logp) in enumerate(
        zip(
            record["completion_ids"],
            record["responses"],
            record["score"],
            record["rollout_logprobs"],
            strict=True,
        )
    ):
        if (
            not text.startswith(prefix)
            or score != math_reward(text, task["target"])
            or len(ids) != len(logp)
        ):
            raise ValueError("Unverified arithmetic trajectory")
        if score:
            from occ_distill.training.trace_consistency import inconsistent

            if false_equalities(text) or (guard == "clauses" and inconsistent(task, text)):
                conflicts += 1
                continue
        answer = final_answer(text)
        if not answer or not re.fullmatch(_NUM, answer):
            continue
        body = text[len(prefix) :]
        start = body.rindex(answer)
        span = digit_span(tokenizer, ids, body, start, start + len(answer))
        if span:
            entries.append((i, *span, score))
    return compare_digits(record, entries), conflicts


def branch_question(task):
    """Select one question-derived operation. Never provide a value, a final or a suffix."""
    ops = relevant_operations(task)
    allowed = [k for k in ops if int(task["target"]) not in k[1:]]
    if not allowed:
        return None
    # Prefer the first task-specific subgoal chosen by the external verifier.
    op, a, b = allowed[0]
    return (op, a, b), f"First calculation:\n{a} {op} {b} ="


def branch_digits(task, record, tokenizer):
    """Score only the first line generated after the independently derived equation prefix."""
    item = branch_question(task)
    if (
        task["id"] != record["id"]
        or not item
        or list(item[0]) != record["operation"]
        or item[1] != record["hint"]
    ):
        raise ValueError("Unverified arithmetic branch")
    answer = relevant_operations(task)[item[0]]
    entries = []
    for i, (ids, text, logp, cut) in enumerate(
        zip(
            record["completion_ids"],
            record["responses"],
            record["rollout_logprobs"],
            record["truncated"],
            strict=True,
        )
    ):
        if len(ids) != len(logp) or tokenizer.decode(ids, skip_special_tokens=True) != text:
            raise ValueError("Invalid sampled branch")
        first, sep, _ = text.partition("\n")
        if not sep and cut:
            continue
        matched = _RESULT.fullmatch(first)
        if not matched:
            continue
        span = digit_span(tokenizer, ids, text, *matched.span(1))
        if span:
            entries.append((i, *span, int(matched[1]) == answer))
    return compare_digits(record, entries)
