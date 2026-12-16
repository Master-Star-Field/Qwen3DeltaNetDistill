"""Independent, seeded retrieval and arithmetic examples for OCC recovery."""

import json
import random
import hashlib
import argparse
from pathlib import Path

_SPLITS = {"train": 1, "validation": 2, "test": 3}


def arithmetic(rng, split):
    a, b = rng.sample(range(3, 35), 2)
    c, d = rng.sample(range(3, 14), 2)
    if split == "train":
        question = (
            f"A workshop ships {a} crates of {c} pieces and {b} crates of {d} pieces. "
            f"It gets back {a} individual pieces. How many pieces are with the customers?"
        )
        result = a * c + b * d - a
        trace = f"The shipments contain {a * c} and {b * d} pieces. Subtract {a} returned pieces."
    elif split == "validation":
        question = (
            f"A library receives {a} cartons of {c} books. It sends {b} books to each of "
            f"{d} schools and still has {a * c} books. "
            "How many books did it have before receiving the cartons?"
        )
        result = b * d
        trace = f"Receiving {a * c} books and ending with {a * c} cancel. It sent {b * d} books."
    else:
        question = (
            f"A station has {a} tanks each holding {c} liters. Each liter fills {d} cups. "
            f"After {b} cups leak, how many cups remain?"
        )
        result = a * c * d - b
        trace = f"{a * c} liters fill {a * c * d} cups. Subtract the {b} cups that leaked."
    return question, str(result), f"{trace}\n#### {result}"


def retrieval(rng, split, rows):
    if rows < 8:
        raise ValueError("At least eight rows are required")
    owners = rng.sample(range(10000, 99999), rows)
    values = rng.sample(range(10000000, 99999999), rows)
    owner = owners[0]
    count = rng.randint(2, 6)
    owners[:count] = [owner] * count
    records = list(zip(owners, values, strict=True))
    rng.shuffle(records)
    targets = [str(value) for key, value in records if key == owner]
    if split == "train":
        lines = [f"Registry account {key} received parcel {value}." for key, value in records]
        query = f"List every parcel assigned to account {owner}."
    elif split == "validation":
        lines = [f"Log entry: pallet {value} is assigned to bay {key}." for key, value in records]
        query = f"Which pallet IDs appear for bay {owner}?"
    else:
        lines = [f"{value} | station {key} | confirmed" for key, value in records]
        query = f"Extract all confirmed record IDs for station {owner}."
    return "\n".join([*lines, query]), targets, "#### " + ", ".join(targets)


def build(split, count, rows, seed):
    rng = random.Random((seed << 8) | _SPLITS[split])
    suffix = "\nWrite the final answer on its own line after ####."
    seen = set()
    for _ in range(count):
        for kind in ("math", "retrieval"):
            while True:
                prompt, target, solution = (
                    arithmetic(rng, split) if kind == "math" else retrieval(rng, split, rows)
                )
                key = hashlib.sha256(prompt.encode()).hexdigest()
                if key not in seen:
                    break
            seen.add(key)
            yield dict(
                id=key,
                split=split,
                kind=kind,
                prompt=prompt + suffix,
                target=target,
                solution=solution,
            )


def frequency_task(rng, split, rows):
    counts = rng.sample(range(3, 10), 4)
    words = rng.sample(range(10000, 99999), rows)
    distractors = words[4 : 4 + rows - sum(counts)]
    items = distractors + [
        word for word, count in zip(words[:4], counts, strict=True) for _ in range(count)
    ]
    rng.shuffle(items)
    label = {"train": "scanned tag", "validation": "inventory label", "test": "ticket ID"}[split]
    lines = [f"Record {i + 1}: {label} {word}." for i, word in enumerate(items)]
    targets = [
        str(word) for word, _ in sorted(zip(words[:4], counts, strict=True), key=lambda x: -x[1])
    ]
    prompt = "\n".join([*lines, f"List the four most frequent {label}s, most frequent first."])
    return prompt, targets


def variable_task(rng, split, rows):
    names = [f"v{x}" for x in rng.sample(range(10000, 99999), rows)]
    identifiers = rng.sample(range(10000000, 99999999), rows)
    direct, chain = names[: rows - 5], names[rows - 5 :]
    original = rng.choice(direct)
    symbol = {"train": "=", "validation": "copies", "test": "inherits"}[split]
    chain_lines = [
        f"{name} {symbol} {parent}."
        for name, parent in zip(chain, [original, *chain[:-1]], strict=True)
    ]
    distractors = [
        f"{name} holds {value}."
        for name, value in zip(direct, identifiers[: len(direct)], strict=True)
    ]
    rng.shuffle(distractors)
    indices = sorted(rng.sample(range(rows), len(chain)))
    for index, line in zip(indices, chain_lines, strict=True):
        distractors.insert(index, line)
    distractor_lookup = dict(zip(direct, identifiers[: len(direct)], strict=True))
    queried = rng.sample(direct, 2) + [chain[-1], chain[-2]]
    rng.shuffle(queried)
    targets = [
        str(distractor_lookup[name] if name in distractor_lookup else distractor_lookup[original])
        for name in queried
    ]
    prompt = "\n".join(
        [
            *distractors,
            "Return the values of these variables in order: " + ", ".join(queried) + ".",
        ]
    )
    return prompt, targets


def build_long_recovery(split, count, rows, seed):
    if not 32 <= rows <= 10_000:
        raise ValueError("The frequency and tracking curriculum requires 32РІР‚вЂњ10,000 rows")
    rng = random.Random((seed << 8) | (_SPLITS[split] + 8))
    for _ in range(count):
        for kind, task in (("frequency", frequency_task), ("variable_tracking", variable_task)):
            prompt, target = task(rng, split, rows)
            prompt += "\nWrite the ordered answer as a comma-separated list after ####."
            yield dict(
                id=hashlib.sha256(prompt.encode()).hexdigest(),
                split=split,
                kind=kind,
                prompt=prompt,
                target=target,
                solution="#### " + ", ".join(target),
                ordered=True,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=_SPLITS, required=True)
    parser.add_argument("--per-domain", type=int, default=128)
    parser.add_argument("--retrieval-rows", type=int, default=512)
    parser.add_argument("--seed", type=int, default=2926)
    parser.add_argument("--ordered-retrieval", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.per_domain <= 1000 or not 8 <= args.retrieval_rows <= 10_000:
        parser.error("Use 1 to 1,000 examples per domain and 8 to 10,000 retrieval rows")
    generator = build_long_recovery if args.ordered_retrieval else build
    with args.output.open("x", encoding="utf-8") as stream:
        for record in generator(args.split, args.per_domain, args.retrieval_rows, args.seed):
            stream.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
