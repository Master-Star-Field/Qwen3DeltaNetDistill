"""Frozen, zero-shot external questions. No targets or explanations are rendered."""

import re
import json
import math
import hashlib
from statistics import mean
from collections import Counter

SUITES = ("BoolQ", "CommonsenseQA")
LABELS = "ABCDE"
COUNT = 128
LENGTH = 512
SEED = "occ-unseen-20261212"


def pin(obj):
    s = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256((SEED + s).encode()).hexdigest()


def validate(rows, arm):
    if arm not in ("A", "B", "C") or len(rows) != 2 * COUNT:
        raise ValueError("Unexpected external evaluation")
    if len({r["id"] for r in rows}) != len(rows) or len(
        {r["question"].strip().casefold() for r in rows}
    ) != len(rows):
        raise ValueError("Repeated external question")
    for j, dataset in enumerate(SUITES):
        bank = rows[j * COUNT : (j + 1) * COUNT]
        if len({r["source_row"] for r in bank}) != COUNT or [r["id"] for r in bank] != sorted(
            r["id"] for r in bank
        ):
            raise ValueError("Source order mismatch")
        if not j and len({r["context"] for r in bank}) != COUNT:
            raise ValueError("Repeated passage")
        for r in bank:
            if set(r) != {
                "id",
                "question",
                "options",
                "target",
                "context",
                "source_row",
                "dataset",
            }:
                raise ValueError("Unapproved fields")
            choices = r["options"]
            if (
                r["dataset"] != dataset
                or not re.fullmatch(r"[a-f0-9]{64}", r["id"])
                or type(r["source_row"]) is not int
                or r["source_row"] < 0
                or type(r["target"]) is not int
                or r["target"] not in range(len(choices))
                or type(choices) is not list
                or len(choices) != (5 if j else 2)
                or len(set(choices)) != len(choices)
                or (not j and choices != ["Yes", "No"])
                or bool(r["context"]) != (not j)
            ):
                raise ValueError("Invalid source question")
            for text in [r["question"], *choices] + ([r["context"]] if not j else []):
                if not text.strip() or any(s in text for s in ("<|", "|>", "<think>", "</think>")):
                    raise ValueError("Malformed question text")


def orders(rows, arm):
    """Shuffle target slots independently of prompt content, balanced to one example."""
    validate(rows, arm)
    for j, suite in enumerate(SUITES):
        size = 5 if j else 2
        slots = [i % size for i in range(COUNT)]
        indices = sorted(range(COUNT), key=lambda i: pin([suite, arm, "balance", i]))
        locations = dict(zip(indices, slots, strict=True))
        for i, row in enumerate(rows[j * COUNT : (j + 1) * COUNT]):
            target = row["target"]
            other = sorted(
                (q for q in range(size) if q != target), key=lambda q: pin([arm, row["id"], q])
            )
            other.insert(locations[i], target)
            yield row, (other, [other[-1]] + other[:-1])


def prompt(row, order):
    if sorted(order) != list(range(len(row["options"]))):
        raise ValueError("Bad permutation")
    text = "Choose the best answer. Respond with the letter only.\n"
    if row["context"]:
        text += "Passage: " + row["context"] + "\n"
    text += "Question: " + row["question"].removesuffix("?") + "?\n"
    text += "\n".join(f"{LABELS[i]}. {row['options'][k]}" for i, k in enumerate(order))
    return (
        "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def prepare(rows, arm, encode):
    entries = []
    letters = [encode(s) for s in LABELS]
    if any(len(v) != 1 for v in letters) or len({v[0] for v in letters}) != len(letters):
        raise ValueError("Choice labels must be distinct single tokens")
    for row, pair in orders(rows, arm):
        for j, order in enumerate(pair):
            text = prompt(row, order)
            tokens = encode(text)
            if not 1 <= len(tokens) <= LENGTH:
                raise ValueError("No cropping permitted")
            entries.append(
                dict(
                    id=row["id"],
                    dataset=row["dataset"],
                    view=j,
                    order=order,
                    answer=order.index(row["target"]),
                    ids=tokens,
                    prompt_hash=pin(tokens),
                )
            )
    if len({r["prompt_hash"] for r in entries}) != len(entries):
        raise ValueError("Token duplication")
    return entries, dict(
        arm=arm,
        source_sha256=pin(rows),
        tokens=sum(len(r["ids"]) for r in entries),
        layout_sha256=pin(entries),
        labels=[v[0] for v in letters],
        views=len(entries),
        unique=len(rows),
    )


def metrics(samples):
    if len(samples) != 2 * COUNT:
        raise ValueError("A full suite is required")
    exact, agree, stuck = [], [], []
    if len({x["id"] for x in samples}) != COUNT:
        raise ValueError("A question was reused")
    label_count = len(samples[0]["order"])
    if label_count not in (2, 5):
        raise ValueError("Unsupported choice count")
    for i in range(0, len(samples), 2):
        a, b = samples[i : i + 2]
        if (
            a["id"] != b["id"]
            or a["dataset"] != b["dataset"]
            or (a["view"], b["view"]) != (0, 1)
            or b["order"] != [a["order"][-1]] + a["order"][:-1]
            or (a["answer"] + 1) % label_count != b["answer"]
        ):
            raise ValueError("Invalid pair alignment")
        for row in (a, b):
            scores = row["logits"]
            if (
                sorted(row["order"]) != list(range(label_count))
                or len(scores) != label_count
                or not all(math.isfinite(v) for v in scores)
                or row["answer"] not in range(label_count)
                or max(range(label_count), key=scores.__getitem__) != row["predicted"]
                or not 0 <= row["gold_mass"] <= 1
                or type(row["off_list"]) is not bool
            ):
                raise ValueError("Invalid observation")
        exact.append(all(q["predicted"] == q["answer"] for q in [a, b]))
        agree.append(a["order"][a["predicted"]] == b["order"][b["predicted"]])
        stuck.append(a["predicted"] == b["predicted"])
    counts = Counter(r["answer"] for r in samples[::2])
    if set(counts) != set(range(label_count)) or max(counts.values()) - min(counts.values()) > 1:
        raise ValueError("Biased order")
    return dict(
        pairs=len(exact),
        joint=mean(exact),
        accuracy=mean(q["predicted"] == q["answer"] for q in samples),
        agreement=mean(agree),
        same_letter=mean(stuck),
        off_list=mean(q["off_list"] for q in samples),
        gold_mass=mean(q["gold_mass"] for q in samples),
    )
