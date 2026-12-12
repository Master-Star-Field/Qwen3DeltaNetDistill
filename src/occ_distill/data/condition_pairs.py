"""Independent fictional registers. Each group changes the question but never the evidence.

Training and validation use different entity names, output words, report templates
and questions. Existing diagnostic prompts and benchmark examples are never imported.
"""

import re
import random
from collections import Counter

from occ_distill.data.holdout_guard import digest

PEOPLE = {
    "train": "Ada Neil Hugh Ruth Iris Leo Ray Tina Felix Lynn Mike Ann Omar Tess Vera Zoe".split(),
    "validation": (
        "Jade Pedro June Sean Kai Jill Doug Mira Dean Helen Ivan Amy Luis Sage Maya Hugo"
    ).split(),
}
ICONS = {
    "train": (
        "apple glass boat tiger book river chair horse "
        "piano bread road ring clock lemon coffee music"
    ).split(),
    "validation": (
        "lake key bird table moon star fire snow cloud tree smile flower watch light"
    ).split(),
}
KINDS = ("read", "verify", "relay", "compare")
VIEWS = ("original", "rewrite", "flip", "flip_rewrite")


def render(split, kind, people, words, pair, test):
    """The compared prompts share an identical context, including the proposed claim."""
    if split not in PEOPLE or kind not in KINDS:
        raise ValueError("Invalid training or validation condition")
    if (
        len(people) != len(words)
        or len(people) < 4
        or len(set(people)) != len(people)
        or len(set(words)) != len(words)
        or not set(people).issubset(PEOPLE[split])
        or not set(words).issubset(ICONS[split])
        or len(set(pair)) != 2
        or len(pair) != 2
        or not set(pair).issubset(range(len(people)))
        or test not in pair
    ):
        raise ValueError("Malformed register")
    train = split == "train"
    binary = kind in ("verify", "compare")
    if kind == "relay" and max(pair) == len(words) - 1:
        raise ValueError("No following entry")
    if kind == "compare" and abs(pair[0] - pair[1]) < 2:
        raise ValueError("Need an independent reference entry")
    ref = (pair[0] + pair[1]) // 2
    if train:
        context = "Contest badges in arrival order, earliest first.\n" + "\n".join(
            f"{p} has the {w}." for p, w in zip(people, words, strict=True)
        )
        instruction = "Use Yes or No." if binary else "Write the badge word alone."
        labels = ("Yes", "No")
    else:
        context = (
            "The museum log below lists visitors and stamps, from first to last.\n"
            + "\n".join(f"{p} received {w}." for p, w in zip(people, words, strict=True))
        )
        instruction = "Return True or False." if binary else "Give the exact stamp name."
        labels = ("True", "False")
    queries = []
    expected = []
    for index in pair:
        p = people[index]
        icon = words[test]
        person = people[ref]
        if kind == "read":
            phrases = (
                (f"Which badge does {p} have?", f"Name the badge held by {p}.")
                if train
                else (f"Identify the stamp issued to {p}.", f"What did the museum give {p}?")
            )
            answer = words[index]
        elif kind == "verify":
            phrases = (
                (f"Does {p} have the {icon}?", f"Is the {icon} assigned to {p}?")
                if train
                else (
                    f"Check the claim that {p} got {icon}.",
                    f"The stamp given to {p} was {icon}. Is this statement true?",
                )
            )
            answer = labels[int(index != test)]
        elif kind == "relay":
            phrases = (
                (
                    f"Which badge belongs to the arrival right after {p}?",
                    f"Give the badge of the next contestant following {p}.",
                )
                if train
                else (
                    f"Read the stamp on the row immediately below {p}.",
                    f"After finding {p}, move one line down. Which stamp is there?",
                )
            )
            answer = words[index + 1]
        else:
            phrases = (
                (f"Did {p} arrive before {person}?", f"Was {person} later than {p}?")
                if train
                else (
                    f"Evaluate whether {p} preceded {person}.",
                    f"The log puts {person} after {p}. Is this correct?",
                )
            )
            answer = labels[int(index > ref)]
        queries.extend(context + "\n" + s + " " + instruction for s in phrases)
        expected.append(answer)
    if len(set(queries)) != 4 or expected[0] == expected[1]:
        raise ValueError("Changes must be identifiable")
    return dict(split=split, kind=kind, key=digest(queries), views=queries, answers=expected)


def candidates(split, count, seed):
    if count <= 0 or count % 8 or split not in PEOPLE:
        raise ValueError("Need balanced groups for each domain")
    rng = random.Random(f"occ-condition-v1:{seed}:{split}")
    results = []
    for rep in range(count // 4):
        for kind in KINDS:
            size = rng.choice((5, 7, 9) if split == "train" else (6, 8, 10))
            names = rng.sample(PEOPLE[split], size)
            words = rng.sample(ICONS[split], size)
            while True:
                x, y = sorted(rng.sample(range(size - int(kind == "relay")), 2))
                if kind != "compare" or y >= x + 2:
                    break
            if rep % 2:
                x, y = y, x
            pair = [x, y]
            test = (min(x, y) if (rep // 2) % 2 == 0 else max(x, y)) if kind == "verify" else x
            results.append(render(split, kind, names, words, pair, test))
    rng.shuffle(results)
    return results


def solve_view(split, kind, prompt):
    """Parse only the final rendered text. The generating tuple is deliberately unavailable."""
    lines = prompt.splitlines()
    q = lines[-1]
    matches = [
        re.fullmatch(r"([A-Z][a-z]+) (?:has the|received) ([a-z]+)\.", s) for s in lines[1:-1]
    ]
    if any(m is None for m in matches):
        raise ValueError("Cannot parse register")
    names = [m[1] for m in matches]
    badges = [m[2] for m in matches]
    if len(set(names)) != len(names) or len(set(badges)) != len(badges):
        raise ValueError("Duplicated entry")
    person = [word for word in re.findall("[A-Za-z]+", q) if word in names]
    symbol = [word for word in re.findall("[A-Za-z]+", q) if word in badges]
    if len(person) != (2 if kind == "compare" else 1):
        raise ValueError("Ambiguous referent")
    position = names.index(person[0])
    if kind in ("read", "relay"):
        if symbol:
            raise ValueError("Answer leaked into question")
        return badges[position + int(kind == "relay")]
    labels = ("Yes", "No") if split == "train" else ("True", "False")
    if kind == "verify":
        if len(symbol) != 1:
            raise ValueError("Need a single statement")
        value = symbol[0] == badges[position]
    elif kind == "compare":
        earlier = " before " in q or " preceded " in q
        later = " later than " in q or " after " in q
        if earlier == later:
            raise ValueError("Ambiguous order")
        value = (position < names.index(person[1])) == earlier
    else:
        raise ValueError("Unknown kind")
    return labels[0 if value else 1]


def verify(rows, split, count):
    if len(rows) != count or not count or count % 8:
        raise ValueError("Unexpected group count")
    contexts = set()
    ids = set()
    for r in rows:
        queries = r["views"]
        answers = r["answers"]
        prefix = queries[0].rsplit("\n", 1)[0]
        if (
            r["split"] != split
            or r["kind"] not in KINDS
            or digest(queries) != r["key"]
            or len(set(queries)) != 4
            or len(queries) != 4
            or len(set(answers)) != 2
            or len(answers) != 2
            or prefix in contexts
            or r["key"] in ids
            or any(t.rsplit("\n", 1)[0] != prefix for t in queries)
            or any(
                solve_view(split, r["kind"], q) != answers[i // 2] for i, q in enumerate(queries)
            )
        ):
            raise ValueError("Question label or context mismatch")
        contexts.add(prefix)
        ids.add(r["key"])
    if Counter(r["kind"] for r in rows) != Counter({k: count // 4 for k in KINDS}):
        raise ValueError("Unbalanced families")
    for kind in ("compare", "verify"):
        n = sum(r["answers"][0] in ("Yes", "True") for r in rows if r["kind"] == kind)
        if n != count // 8:
            raise ValueError("Unbalanced claim direction")
    return ids


def encode(rows, tokenizer):
    def tokens(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    result = []
    for r in rows:
        options = [tokens(" " + ans) for ans in r["answers"]]
        if [len(x) for x in options] != [1, 1] or options[0] == options[1]:
            raise ValueError("Answer must distinguish two single-token continuations")
        ids = []
        for i, q in enumerate(r["views"]):
            chat = (
                "<|im_start|>user\n"
                + q
                + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"
            )
            x = tokens(chat)
            if tokens(chat + " " + r["answers"][i // 2]) != x + options[i // 2]:
                raise ValueError("Token boundary changed")
            ids.append(x)
        result.append(dict(key=r["key"], kind=r["kind"], ids=ids, choices=[c[0] for c in options]))
    return result
