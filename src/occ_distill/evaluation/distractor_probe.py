"""Evaluation only. Move or replace a three-digit distractor without changing a product."""

import random
from collections import Counter

from occ_distill.data.holdout_guard import digest

SEED = 1397013
COUNT = 96
ARMS = ("bare", "early", "late", "expression", "account", "reminder")
INSTRUCTION = "Give only the product as a single integer. Do not write an explanation."


def schedule():
    """One bare control and five paired conditions per distinct product problem.

    Equal numbers of even and odd products. One same-parity and one opposite-parity
    foil per pair, in counterbalanced order. No distractor is a correct answer.
    """
    rng = random.Random(SEED)
    products = set()
    for i in range(COUNT):
        parity = i % 2
        while True:
            a = rng.randint(7, 18)
            b = rng.randint(21, 65)
            product = a * b
            if 200 <= product <= 990 and product % 2 == parity and product not in products:
                break
        products.add(product)
        first = rng.randrange(100 + (i // 2) % 2, product, 2)
        second = rng.randrange(101 - (i // 2) % 2, product, 2)
        yield i, a, b, first, second


def make_plan():
    tasks = []
    for world, a, b, left, right in schedule():
        main = f"Multiply {a} by {b}."
        for arm in ARMS:
            for side, c in enumerate([left, right]):
                if arm == "bare" and side:
                    continue
                tag = f"Package number {c}."
                prompt = {
                    "bare": main,
                    "early": f"{tag} {main}",
                    "late": f"{main} {tag}",
                    "expression": f"For ({a} × {b}) − {c}, find the product before subtracting.",
                    "account": (
                        f"There were {a} trays with {b} counters on each. Then {c} counters "
                        "were removed. How many counters were there before removal?"
                    ),
                    "reminder": f"{main} {tag}",
                }[arm]
                prefix = "Product:" + (f" {a} × {b} =" if arm == "reminder" else "")
                tasks.append(
                    dict(
                        world=world,
                        arm=arm,
                        side=side,
                        prompt=prompt + "\n" + INSTRUCTION,
                        prefix=prefix,
                    )
                )
    return tasks


def encode(plan, tokenizer, cfg):
    if digest(plan) != cfg["plan_sha256"] or plan != make_plan():
        raise ValueError("Unpinned arithmetic contexts")
    items = []
    for row in plan:
        prefix = tokenizer.encode(row["prefix"], add_special_tokens=False)
        if tokenizer.decode(prefix) != row["prefix"]:
            raise ValueError("Unexpected product prefix")
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        items.append(
            {key: row[key] for key in ("world", "side", "arm")} | {"prompt_ids": ids + prefix}
        )
    grouped = Counter(r["arm"] for r in items)
    if grouped != {k: COUNT if k == "bare" else 2 * COUNT for k in ARMS}:
        raise ValueError("Missing or repeated arm")
    if len({tuple(r["prompt_ids"]) for r in items}) != len(plan):
        raise ValueError("Repeated probe")
    items.sort(key=lambda r: len(r["prompt_ids"]))
    if digest(items) != cfg["tokens_sha256"]:
        raise ValueError("Unverified arithmetic tokenization")
    return items
