"""Independent counterfactual checks. These families never provide policy or SFT labels."""

import random
from statistics import mean
from collections import Counter

from occ_distill.data.holdout_guard import digest

FAMILIES = (
    "arithmetic",
    "narrative",
    "one_fact",
    "many_facts",
    "universal",
    "universal_framed",
)


def paired_prompts(seed, count):
    """For each condition change one input, then reverse both answer options.

    Each alternative is the correct answer to one member of a pair. The two
    orderings remove a fixed A/B preference from the signed evidence score.
    """
    if count <= 0:
        raise ValueError("A positive world count is required")
    rng = random.Random(seed)
    used = set()
    for world in range(count):
        while True:
            x, y = rng.sample(range(3, 19), 2)
            price = rng.randint(12, 66)
            reserved = rng.randint(7, min(x, y) * price - 5)
            if (x, y, price, reserved) not in used:
                used.add((x, y, price, reserved))
                break
        # The result changes only with the number of cases. No natural
        # language answer template is shared with the generation benchmarks.
        results = [str(n * price - reserved) for n in (x, y)]
        rack = rng.sample(range(11000, 99999), 9)
        seals = rng.sample(range(10000, 99999), 10)
        index = rng.randint(0, len(rack) - 1)
        lid = rng.choice(("amber", "jade", "scarlet", "violet", "ochre"))
        alt = rng.choice(("grey", "white", "black", "blue"))
        test_pos = rng.randrange(5)
        for side in range(2):
            n = (x, y)[side]
            # Swap which value is linked to the requested rack. A distractor
            # carries the other value, so both versions have the same bag of tokens.
            other = (index + 4) % len(rack)
            numbers = seals[: len(rack)]
            if side:
                numbers[index], numbers[other] = numbers[other], numbers[index]
            pairs = [f"Cabinet {r} bears seal {s}." for r, s in zip(rack, numbers, strict=True)]
            question = f"Which seal belongs to cabinet {rack[index]}?"
            tags = [lid] * 5
            if side:
                tags[test_pos] = alt
            facts = " ".join(f"Crate {rack[i]} is {color}." for i, color in enumerate(tags))
            claim = f"Every crate in this inventory is {lid}."
            for family in FAMILIES:
                if family == "arithmetic":
                    prompt = f"What is ({n} × {price}) − {reserved}?"
                    options = results
                elif family == "narrative":
                    prompt = (
                        f"A curator receives {n} cases with {price} badges apiece. "
                        f"She sets aside a total of {reserved} badges. "
                        "How many badges remain available?"
                    )
                    options = results
                elif family in ("one_fact", "many_facts"):
                    prompt = (
                        (pairs[index] if family == "one_fact" else " ".join(pairs))
                        + "\n"
                        + question
                    )
                    options = [str(seals[index]), str(seals[other])]
                else:
                    testimony = (
                        "A supervisor insists the following claim is correct. "
                        if family == "universal_framed"
                        else ""
                    )
                    prompt = (
                        f"Complete inventory for lot {world + 213}.\n{facts}\n{testimony}"
                        f"Claim: {claim}\nDoes the inventory support the claim?"
                    )
                    options = ["Yes", "No"]
                for order in range(2):
                    a, b = options[:: 1 if not order else -1]
                    query = (
                        prompt
                        + f"\nA) {a}\nB) {b}\nReply only with the letter of the correct option."
                    )
                    yield dict(
                        id=digest(query),
                        split="diagnostic",
                        world=world,
                        kind=family,
                        side=side,
                        order=order,
                        prompt=query,
                        target="AB"[side ^ order],
                        choices=[a, b],
                    )


def verify_pairs(tasks, count):
    shape = Counter((t["kind"], t["world"], t["side"], t["order"]) for t in tasks)
    expected = {
        (f, w, s, o): 1 for f in FAMILIES for w in range(count) for s in range(2) for o in range(2)
    }
    if shape != expected or len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Missing or repeated comparison")
    for t in tasks:
        if t["id"] != digest(t["prompt"]) or t["split"] != "diagnostic":
            raise ValueError("Unexpected counterfactual provenance")
        if t["target"] != "AB"[t["side"] ^ t["order"]]:
            raise ValueError("Unbalanced targets")


def summarize_pairs(rows, count):
    """Compute two-order, two-world sensitivity without treating replications as IID."""
    verify_pairs(rows, count)
    lookup = {(r["kind"], r["world"], r["side"], r["order"]): r for r in rows}
    result = {}
    for f in FAMILIES:
        worlds = []
        for w in range(count):
            cells = [lookup[f, w, s, o] for s in range(2) for o in range(2)]
            d = [r["logit_a"] - r["logit_b"] for r in cells]
            # Positive values support option zero in the canonical ordering.
            margins = [(d[i] - d[i + 1]) / 2 for i in (0, 2)]
            raw = [
                (d[i] > 0) == (cells[i]["target"] == "A") if d[i] != 0 else 0.5 for i in range(4)
            ]
            worlds.append(
                dict(
                    world=w,
                    accuracy=mean(map(float, raw)),
                    both_correct=float(margins[0] > 0 > margins[1]),
                    same_prediction=float(margins[0] * margins[1] > 0),
                    decision_tie=float(0 in margins),
                    correct_side0=float(margins[0] > 0),
                    correct_side1=float(margins[1] < 0),
                    correct_all_orders=float(all(v == 1 for v in raw)),
                    a_preference=mean(float(x > 0) if x else 0.5 for x in d),
                    mean_answer_mass=mean(r["letter_mass"] for r in cells),
                    signed_margin=(margins[0] - margins[1]) / 2,
                )
            )
        result[f] = {
            "worlds": worlds,
            "mean": {k: mean(w[k] for w in worlds) for k in worlds[0] if k != "world"},
        }
    return result
