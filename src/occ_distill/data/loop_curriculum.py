"""Original procedural problems for recovery and independent policy checks.

No benchmark input, example, reference answer or teacher completion is used here.
All arithmetic targets are generated from integral quantities with exact traces.
"""

import re
import math
import random
from collections import Counter

from occ_distill.data.holdout_guard import digest

NAMES = "Bela Inez Zoya Avery Camden Malin Kiran Noor Maxine Nina Jun Rico Olga Tory Ellis".split()
ITEMS = "tiles pencils stamps beads seedlings books lanterns posters towels brushes badges".split()
PLACES = "workshop orchard depot studio clubhouse factory stall warehouse gallery".split()
SETS = {
    "train": ("the morning log", "batch", "bin", "receipt"),
    "validation": ("the noon record", "lot", "locker", "ticket"),
    "policy": ("the evening journal", "shipment", "bay", "voucher"),
    "policy_dev": ("the night report", "load", "shelf", "slip"),
}
MATH_SPECS = (
    "balance",
    "pack",
    "rate",
    "reverse_amount",
    "fraction_left",
    "discount",
    "travel",
    "target_average",
    "ratio",
    "elapsed",
    "change",
    "overlap",
    "area",
    "two_rates",
    "exchange",
    "round_up",
)
LONG_SPECS = ("key_lookup", "ordered_ids", "count_tags", "follow_links")


def math_problem(rng, family):
    name, other = rng.sample(NAMES, 2)
    item = rng.choice(ITEMS)
    place = rng.choice(PLACES)
    a, b, c = rng.sample(range(3, 32), 3)
    d, e = rng.sample(range(2, 10), 2)
    if family == "balance":
        n = a * b + c
        sold = rng.randint(1, n)
        return (
            f"{name} puts {a} trays of {b} {item} and another {c} loose {item} on sale. "
            f"{sold} are sold. How many are unsold?",
            f"{a} × {b} + {c} = {n}. {n} − {sold} = {n - sold}.",
            n - sold,
        )
    if family == "pack":
        n = a * b
        return (
            f"A {place} has {a} cases of {b} {item}. It fills small bags with {d} each. "
            "After making as many full bags as possible, how many items are outside the bags?",
            f"There are {n} items. {n} = {n // d} × {d} + {n % d}.",
            n % d,
        )
    if family == "rate":
        return (
            f"{name} labels {a * d} parcels every {d} minutes at a steady rate. "
            f"{other} labels {b * e} every {e} minutes. If they work together for {c} minutes, "
            "how many parcels do they label?",
            f"Their rates are {a} and {b} per minute. ({a} + {b}) × {c} = {(a + b) * c}.",
            (a + b) * c,
        )
    if family == "reverse_amount":
        gain = rng.randint(2, a * b + c - 1)
        return (
            f"At a {place} there are now {c} {item}. Earlier {gain} more arrived, "
            f"then {a} groups each took {b}. How many were there before the delivery?",
            f"Restore {a * b} and undo the delivery. {c} + {a * b} − {gain} = {c + a * b - gain}.",
            c + a * b - gain,
        )
    if family == "fraction_left":
        part = rng.randrange(1, d)
        sold = rng.randint(1, a * (d - part))
        return (
            f"Of {a * d} {item}, {part}/{d} were donated. Then {sold} others were sold. "
            "How many were neither sold nor donated?",
            f"Donated {a * part}. Remaining {a * d} − {a * part} − "
            f"{sold} = {a * (d - part) - sold}.",
            a * (d - part) - sold,
        )
    if family == "discount":
        pct = rng.choice([10, 15, 20, 25, 30, 35, 40])
        cost = a * 20
        net = cost * (100 - pct) // 100
        return (
            f"{name} orders {d} crates. Each lists at {cost} dollars with {pct}% off. "
            f"Delivery costs {b} dollars once per order. How many dollars does the order cost?",
            f"Each costs {cost} × {100 - pct}/100 = {net}. "
            f"Total {d} × {net} + {b} = {d * net + b}.",
            d * net + b,
        )
    if family == "travel":
        return (
            f"A van moves at {a * 3} km/h for {d} hours, then {b * 4} km/h for {e} hours. "
            f"It has {c} km left. What is the route length in km?",
            f"Covered {a * 3 * d} + {b * 4 * e} km. Add {c} km to get {a * 3 * d + b * 4 * e + c}.",
            a * 3 * d + b * 4 * e + c,
        )
    if family == "target_average":
        mean = max(a, b, c) + d
        return (
            f"{name} has scored {a}, {b} and {c} points in three rounds. "
            f"How many points in round four would give a mean of {mean}?",
            f"Need {4 * mean} total. Subtract {a + b + c} to get {4 * mean - a - b - c}.",
            4 * mean - a - b - c,
        )
    if family == "ratio":
        return (
            f"There are {a * (d + e)} {item} in two colors. The ratio of blue to red is {d}:{e}. "
            "How many are blue?",
            f"Each part is {a * (d + e)} / {d + e} = {a}. Blue has {a * d}.",
            a * d,
        )
    if family == "elapsed":
        start = rng.randrange(6 * 60, 10 * 60)
        duration = rng.randrange(90, 401)
        end = start + duration
        return (
            f"The {place} opened at {start // 60:02}:{start % 60:02} and closed at "
            f"{end // 60:02}:{end % 60:02} on the same day. One closure lasted {c} minutes. "
            "For how many minutes was it open?",
            f"Elapsed {end} − {start} = {duration} minutes. Open for {duration - c}.",
            duration - c,
        )
    if family == "change":
        cost = a * d + b * e
        return (
            f"{name} pays {cost + c} dollars for {d} {item} at {a} dollars per item and "
            f"{e} jars at {b} dollars each. What change should {name} get in dollars?",
            f"Cost {a * d} + {b * e} = {cost}. Change {cost + c} − {cost} = {c}.",
            c,
        )
    if family == "overlap":
        return (
            f"At a club, {a + c} members swim and {b + c} run. Exactly {c} do both. "
            f"Another {d} do neither. How many members does the club have?",
            f"Count both once. {a + c} + {b + c} − {c} + {d} = {a + b + c + d}.",
            a + b + c + d,
        )
    if family == "area":
        area = (a + 2 * d) * (b + 2 * d) - a * b
        return (
            f"A rectangular plot measures {a} m by {b} m. A path {d} m wide surrounds it "
            "on the outside, including the corners. Find the path area in square meters.",
            f"Outer area {(a + 2 * d) * (b + 2 * d)}. Subtract {a * b} to get {area}.",
            area,
        )
    if family == "two_rates":
        return (
            f"A machine makes {a} {item} per hour for {d} hours. Another makes {b} per hour "
            f"for {e} hours. Inspectors reject {c % (a * d + b * e)} items. How many pass?",
            f"Produced {a * d} + {b * e}. Accepted {a * d + b * e - c % (a * d + b * e)}.",
            a * d + b * e - c % (a * d + b * e),
        )
    if family == "exchange":
        return (
            f"In a game {d} red counters buy one blue counter and {e} blue counters buy "
            f"one gold counter. {other} wants {a} gold and {b} blue counters. "
            "How many red counters would pay exactly?",
            f"Blue equivalents {a * e + b}. In red counters {(a * e + b) * d}.",
            (a * e + b) * d,
        )
    if family == "round_up":
        need = math.ceil((a * b + c) / d)
        return (
            f"A {place} must send {a} bundles of {b} {item} plus {c} individual ones. "
            f"Bundles may be split. Each parcel holds at most {d} items. "
            "How many parcels are needed at minimum?",
            f"The item count is {a * b + c}. Divide by {d} and round up to {need}.",
            need,
        )
    raise ValueError(family)


def order_problem(rng):
    people = rng.sample(NAMES, 5)
    relations = [f"{a} arrived before {b}." for a, b in zip(people[:-1], people[1:], strict=True)]
    rng.shuffle(relations)
    position = rng.randrange(5)
    which = ("first", "second", "third", "fourth", "last")[position]
    options = rng.sample(people, 5)
    labels = "ABCDE"
    target = labels[options.index(people[position])]
    question = (
        " ".join(relations)
        + f" Who arrived {which}? "
        + " ".join(f"{label}) {name}" for label, name in zip(labels, options, strict=True))
    )
    return question, "Order: " + ", ".join(people) + ".", target


def ledger(rng, family, split, rows):
    if not 24 <= rows <= 5000:
        raise ValueError("Invalid ledger size")
    _, subject, key, noun = SETS[split]
    ids = rng.sample(range(10000000, 99999999), rows)
    keys = rng.sample(range(10000, 99999), rows)
    if family == "key_lookup":
        index = rng.randrange(rows)
        question = f"What {noun} number belongs to {key} {keys[index]}?"
        lines = [f"{key} {k} has {noun} {v}." for k, v in zip(keys, ids, strict=True)]
        return lines, question, [str(ids[index])]
    if family == "ordered_ids":
        indices = sorted(rng.sample(range(rows), rng.randint(2, 5)))
        query = keys[indices[0]]
        for i in indices:
            keys[i] = query
        lines = [f"{subject} {v} goes to {key} {k}." for k, v in zip(keys, ids, strict=True)]
        question = f"Return the {subject} numbers for {key} {query} in their order of appearance."
        return lines, question, [str(ids[i]) for i in indices]
    if family == "count_tags":
        counts = rng.sample(range(3, 8), 3)
        seq = keys[3 : 3 + rows - sum(counts)] + [
            keys[i] for i, count in enumerate(counts) for _ in range(count)
        ]
        rng.shuffle(seq)
        lines = [f"{subject} {i + 1} carries tag {v}." for i, v in enumerate(seq)]
        target = [str(k) for k, _ in Counter(seq).most_common(3)]
        return lines, "Find the three most frequent tags, from most to least frequent.", target
    if family == "follow_links":
        links = rng.randint(2, 6)
        indices = sorted(rng.sample(range(rows), links + 1))
        lines = [f"{key} {k} stores {v}." for k, v in zip(keys, ids, strict=True)]
        for left, right in zip(indices[:-1], indices[1:], strict=True):
            lines[right] = f"{key} {keys[right]} points to {key} {keys[left]}."
        question = f"Follow links from {key} {keys[indices[-1]]}. What value is stored at the end?"
        return lines, question, [str(ids[indices[0]])]
    raise ValueError(family)


def example(split, kind, i, seed, *, rows=64):
    if split not in SETS:
        raise ValueError(split)
    rng = random.Random(f"loop-curriculum-v1|{seed}|{split}|{kind}|{i}|{rows}")
    head = SETS[split][0].capitalize() + ".\n"
    if kind == "math":
        family = MATH_SPECS[i % len(MATH_SPECS)]
        text, trace, number = math_problem(rng, family)
        target = str(number)
        question = (
            head + text + "\nUse at most two short calculations. End with #### and the number."
        )
    elif kind == "ordering":
        family = "order_people"
        text, trace, target = order_problem(rng)
        question = head + text + "\nFinish with #### and the option letter."
    elif kind in LONG_SPECS:
        family = kind
        lines, text, target = ledger(rng, kind, split, rows)
        question = head + "\n".join(lines) + "\n" + text
        question += "\nGive only #### followed by the answer. Separate numbers with commas."
        trace = ""
    else:
        raise ValueError(kind)
    final = ", ".join(target) if isinstance(target, list) else target
    return {
        "id": digest(question),
        "split": split,
        "kind": kind,
        "family": family,
        "prompt": question,
        "solution": (trace + "\n" if trace else "") + "#### " + final,
        "target": target,
        "ordered": kind in ("ordered_ids", "count_tags"),
    }


def encode_chat(tokenizer, task):
    # The pinned OCC tokenizer renders a single no-thinking user/assistant turn like this.
    user, answer = task["prompt"], task["solution"]
    if re.search(r"<\|im_(start|end)\|>", user + answer):
        raise ValueError("Unexpected message marker")
    prefix = f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    text = prefix + "<think>\n\n</think>\n\n" + answer + "<|im_end|>\n"
    encoded = tokenizer.encode(text, add_special_tokens=False)
    mask = [int(len(prefix) <= a < len(text) - 1) for a, _ in encoded.offsets]
    if not any(mask) or tokenizer.decode(encoded.ids, skip_special_tokens=False) != text:
        raise ValueError("Incomplete or lossy encoding")
    return {
        "record_id": task["id"],
        "ids": encoded.ids,
        "assistant": mask,
        "recovery_domain": task["kind"],
        "task_family": task["family"],
        "content_hash": digest(text),
    }
