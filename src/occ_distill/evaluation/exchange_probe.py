"""Evaluation-only intervention on quantity binding and relation direction.

For each of 16 development worlds vary two prices, sentence order, phrasing,
and the direction of one trade. No solved response is given to the model.
"""

import re
import json
import math
from itertools import product

from occ_distill.runtime.io import sha256
from occ_distill.data.holdout_guard import digest
from occ_distill.evaluation.arithmetic_transfer import FORMAT, SUFFIX
from occ_distill.evaluation.arithmetic_transfer import run as generate

EXPRESSION = (
    "Give only one arithmetic expression using the numbers, parentheses and +, * or / "
    "after ####. Do not solve it."
)
QUESTION = re.compile(
    r"In a game (\d+) red counters buy one blue counter and (\d+) blue counters buy "
    r"one gold counter\. (\w+) wants (\d+) gold and (\d+) blue counters\. "
    r"How many red counters would pay exactly\?"
)


def wording(red, blue, subject, gold, extra, *, divide, reverse, cost):
    if cost:
        first = (
            f"one red counter costs {red} blue counters"
            if divide
            else f"one blue counter costs {red} red counters"
        )
        second = f"one gold counter costs {blue} blue counters"
    else:
        first = (
            f"one red counter buys {red} blue counters"
            if divide
            else f"{red} red counters buy one blue counter"
        )
        second = f"{blue} blue counters buy one gold counter"
    (a, b) = (second, first) if reverse else (first, second)
    return (
        f"In a game {a} and {b}. {subject} wants {gold} gold and {extra} blue counters. "
        "How many red counters would pay exactly?"
    )


def world(task):
    if (
        task["kind"] != "math"
        or task["family"] != "exchange"
        or task["split"] != "policy_dev"
        or task["id"] != digest(task["prompt"])
    ):
        raise ValueError("Held-out exchange tasks only")
    intro, question, tail = task["prompt"].splitlines()
    m = QUESTION.fullmatch(question)
    if not m or intro != "The night report." or tail != SUFFIX:
        raise ValueError("Unexpected exchange wording")
    x, y, who, z, w = m.groups()
    r, b, g, d = map(int, (x, y, z, w))
    if r == b or max(r, b) > 9 or min(r, b, g, d) <= 1:
        raise ValueError("Need distinct one-digit rates and nontrivial quantities")
    rows = []

    def add(study, red, blue, extra, divide, reverse, cost, swapped):
        q = wording(red, blue, who, g, extra, divide=divide, reverse=reverse, cost=cost)
        if study == "direction":
            q = "Exchanges at the same rates in both directions are allowed. " + q
        if not rows and q != question:
            raise ValueError("Failed to preserve the original question")
        # Present exactly the same two strings on both sides of the intervention.
        left = f" ({b} * {g} + {extra}) * {r}"
        right = (
            f" ({r} * {g} + {extra}) * {b}"
            if study == "binding"
            else f" ({b} * {g} + {extra}) / {r}"
        )
        rows.append(
            dict(
                id=task["id"],
                study=study,
                swapped=swapped,
                divide=divide,
                cost=cost,
                reverse=reverse,
                body=intro + "\n" + q + "\n",
                options=[left, right],
            )
        )

    for swapped, reverse, cost in product([False, True], repeat=3):
        red, blue = (b, r) if swapped else (r, b)
        add("binding", red, blue, d, False, reverse, cost, swapped)
    # A separate pair tests multiplication against division. Both results are
    # integers, the sum being unchanged between the two exchange directions.
    aligned = d + (-(b * g + d)) % r
    for divide, cost in product([False, True], repeat=2):
        add("direction", r, b, aligned, divide, False, cost, False)
    return rows


def design(directory, cfg, *, verify=True):
    path = directory / "policy_dev.jsonl"
    if (
        path.resolve() != path
        or sha256(path) != cfg["policy_dev.jsonl"]
        or sha256(directory / "manifest.json") != cfg["manifest.json"]
    ):
        raise ValueError("Exchange holdout changed")
    with path.open(encoding="utf-8") as file:
        raw = [json.loads(line) for line in file]
    rows = [row for t in raw if t["family"] == "exchange" for row in world(t)]
    if (
        len(raw) != 48
        or len(rows) != 192
        or len({r["id"] for r in rows}) != 16
        or (verify and cfg["exchange_sha256"] != digest(rows))
    ):
        raise ValueError("Unsealed exchange contrast")
    return rows


def encode(plan, tokenizer):
    marker = tokenizer.encode("####", add_special_tokens=False)
    if not marker or tokenizer.decode(marker) != "####":
        raise ValueError("Wrong response prefix")

    def prompt(text):
        return (
            tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            + marker
        )

    result = []
    for i, r in enumerate(plan):
        options = [tokenizer.encode(text, add_special_tokens=False) for text in r["options"]]
        a, b = options
        if (
            not a
            or a == b
            or len(a) != len(b)
            or any(tokenizer.decode(ids) != s for ids, s in zip(options, r["options"], strict=True))
        ):
            raise ValueError("Need different equal-length lossless expressions")
        result.append(
            dict(
                index=i,
                prompt_ids=prompt(r["body"] + FORMAT),
                expression_ids=prompt(r["body"] + EXPRESSION),
                choices=options,
            )
        )
    return sorted(result, key=lambda r: len(r["prompt_ids"]))


def run(engine, tokenizer, encoded):
    if len(encoded) % 16 or not encoded:
        raise ValueError("Only complete batches")
    records = generate(engine, tokenizer, encoded)
    engine.release_batch()
    for i in range(0, len(records), 8):
        batch = records[i : i + 8]
        prompts = [r["expression_ids"] for r in batch for _ in range(2)]
        choices = [seq for r in batch for seq in r["choices"]]
        scores = engine.score_completions(prompts, choices, tokenizer.pad_token_id, temperature=1.0)
        if len(scores) != 16 or any(
            len(seq) != len(logps) or not all(math.isfinite(x) and x <= 1.0e-6 for x in logps)
            for seq, logps in zip(choices, scores, strict=True)
        ):
            raise ValueError("Incomplete expression likelihoods")
        for j, r in enumerate(batch):
            r["logp"] = scores[2 * j : 2 * j + 2]
    return sorted(records, key=lambda r: r["index"])
