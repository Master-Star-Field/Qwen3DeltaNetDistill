"""Assign an identifier advantage only where its sign agrees with the verifier.

A partially correct list can have a positive group-relative advantage despite
containing unrelated identifiers. Updating all actions in that list also rewards
the distractors. Here the scalar evaluation reward stays fixed. The optional
training mask covers matched result digits on positive trajectories and wrong
result digits on negative trajectories. All credit is on sampled actions.
"""

import re
import math
from statistics import mean
from collections import Counter

from occ_distill.training.verifiable_rewards import final_answer, retrieval_reward

_LIST = re.compile(r"[0-9]+(?:\s*,\s*[0-9]+)*")


def token_ranges(tokenizer, ids, body):
    """Only keep spans traceable to unmodified original actions."""

    def decode(parts):
        return tokenizer.decode(parts, skip_special_tokens=True)

    if decode(ids) != body:
        raise ValueError("Completion and sampled identifiers disagree")
    pieces = [decode([token]) for token in ids]
    if "".join(pieces) == body:
        offset = 0
        for i, piece in enumerate(pieces):
            yield i, offset, offset + len(piece), piece
            offset += len(piece)
    else:
        # Byte-level tokenizers may split one Unicode code point across actions.
        for i, piece in enumerate(pieces):
            if not piece.isascii() or not piece.isdigit():
                continue
            prefix = decode(ids[:i])
            if body.startswith(prefix + piece) and decode(ids[: i + 1]) == prefix + piece:
                yield i, len(prefix), len(prefix) + len(piece), piece


def _matches(tokens, targets, ordered):
    remaining = Counter(targets)
    for i, value in enumerate(tokens):
        if ordered:
            yield i < len(targets) and value == targets[i]
        else:
            matched = remaining[value] > 0
            remaining[value] -= int(matched)
            yield matched


def identifier_credit(record, targets, tokenizer, *, ordered):
    """Build a signed mask without changing the original relative advantages."""
    if not targets or not all(re.fullmatch("[0-9]+", t) for t in targets):
        raise ValueError("Expected numeric synthetic identifiers")
    prefix = record["prefix"]
    if prefix not in ("", "####"):
        raise ValueError("Unexpected conditioning")
    scores = record["score"]
    if len(scores) < 2:
        raise ValueError("Need a group of identifiers")
    center = mean(scores)
    mask = []
    signs = set()
    for ids, response, score in zip(
        record["completion_ids"], record["responses"], scores, strict=True
    ):
        original, _ = retrieval_reward(response, targets, ordered=ordered)
        if original != score or not response.startswith(prefix):
            raise ValueError("Unverified identifier reward")
        row = [False] * len(ids)
        mask.append(row)
        answer = final_answer(response)
        if not answer or not _LIST.fullmatch(answer) or math.isclose(score, center, abs_tol=1e-7):
            continue
        positive = score > center
        start = response.rindex(answer) - len(prefix)
        if start < 0:
            raise ValueError("Identifier position precedes sampled tokens")
        items = list(re.finditer("[0-9]+", answer))
        matched = _matches([x[0] for x in items], targets, ordered)
        spans = list(token_ranges(tokenizer, ids, response[len(prefix) :]))
        for found, correct in zip(items, matched, strict=True):
            if correct != positive:
                continue
            a, b = start + found.start(), start + found.end()
            keep = [
                (i, s)
                for i, left, right, s in spans
                if a <= left < right <= b and s.isascii() and s.isdigit()
            ]
            if "".join(s for _, s in keep) != found[0]:
                continue
            for i, _ in keep:
                row[i] = True
        if any(row):
            signs.add(positive)
    # Avoid an unopposed update where one side could not be aligned.
    if len(signs) != 2:
        return None
    return mask
