"""Independent paired port notices for key binding and selective answerability."""

import itertools
from random import Random
from collections import Counter

from occ_distill.data.holdout_guard import digest

WORLD_COUNT = 96
PIERS = tuple(
    (
        "Amber Aspen Pine Oak Cedar Palm Silver Rainbow Hill Fern Stone Birch Cherry Lime Pearl "
        "Maple Valley Fox Wolf Swan Eagle Whale Shark Violet Gold Rose Lion Ocean Dragon Forest "
        "Moss Flint Clover Beach Falcon Meadow Rock"
    ).split()
)
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
LABELS = {"route": ("north", "south", "unknown"), "enough": ("yes", "no")}
ROLES = ("a", "b", "missing", "conflict")
INTRO = (
    "Ferry notices for independent trips. Only notices matching BOTH the pier and the day "
    "count. The direction is known if at least one notice matches and all matching notices "
    "agree. Otherwise the direction is unknown.\n"
)


def make_routes():
    """Swap exactly two outcomes, keep all counts and the query fixed, reverse order too."""
    rng = Random(46218)
    settings = (
        list(
            itertools.product(
                itertools.permutations(LABELS["route"]),
                itertools.permutations(LABELS["enough"]),
                itertools.product(LABELS["route"][:2], repeat=2),
            )
        )
        * 2
    )
    rng.shuffle(settings)
    rows = []
    for world, (route, enough, foils) in enumerate(settings):
        piers = rng.sample(PIERS, 4)
        a, b, missing, conflict = piers
        day, other, later = rng.sample(DAYS, 3)
        # Complement the two foil directions so every notice set remains balanced.
        flip = {"north": "south", "south": "north"}
        filler = [
            (a, other, foils[0]),
            (b, later, foils[1]),
            (missing, other, flip[foils[0]]),
            (missing, later, flip[foils[1]]),
            (conflict, day, "south"),
            (conflict, day, "north"),
        ]
        order = list(range(8))
        rng.shuffle(order)
        for swap in range(2):
            targets = LABELS["route"][:2][:: 1 - 2 * swap]
            entries = [(a, day, targets[0]), (b, day, targets[1]), *filler]
            for reverse in range(2):
                seq = [entries[i] for i in order[:: 1 - 2 * reverse]]
                text = INTRO + "\n".join(f"Pier {p} | {d} | {v}" for p, d, v in seq)
                for role, pier in zip(ROLES, piers, strict=True):
                    query = text + f"\nRequested trip: Pier {pier} on {day}."
                    for task in LABELS:
                        if task == "route":
                            question = "Which direction applies?"
                            opts = route
                            answer = (
                                targets[0] if pier == a else targets[1] if pier == b else "unknown"
                            )
                        else:
                            question = "Is the direction known?"
                            opts = enough
                            answer = "yes" if pier in (a, b) else "no"
                        prompt = (
                            query
                            + "\n"
                            + question
                            + " Return just one word from "
                            + ", ".join(opts)
                            + "."
                        )
                        rows.append(
                            dict(
                                id=len(rows),
                                world=world,
                                swap=swap,
                                reverse=reverse,
                                role=role,
                                task=task,
                                expected=answer,
                                prompt=prompt,
                                split="evidence-dev",
                            )
                        )
    return rows


def verify_routes(rows):
    if len(rows) != WORLD_COUNT * 32 or len({r["prompt"] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated route question")
    seen = set()
    by_arm = {}
    conditions = {t: Counter() for t in LABELS}
    foil_counts = Counter()
    for i, r in enumerate(rows):
        k = tuple(r[t] for t in ("world", "swap", "reverse", "role", "task"))
        w, s, o, role, t = k
        if (
            k in seen
            or r["id"] != i
            or r["split"] != "evidence-dev"
            or w not in range(WORLD_COUNT)
            or s not in (0, 1)
            or o not in (0, 1)
            or role not in ROLES
            or t not in LABELS
        ):
            raise ValueError("Unexpected route identity")
        seen.add(k)
        if not r["prompt"].startswith(INTRO):
            raise ValueError("Missing decision rule")
        *table, question, instruction = r["prompt"].removeprefix(INTRO).splitlines()
        records = [item.removeprefix("Pier ").split(" | ") for item in table]
        if (
            len(set(table)) != 8
            or len(records) != 8
            or sorted(Counter(p for p, _, _ in records).values()) != [2] * 4
        ):
            raise ValueError("Unbalanced pier records")
        if Counter(v for _, _, v in records) != {"north": 4, "south": 4}:
            raise ValueError("Unbalanced directions")
        if not question.startswith("Requested trip: Pier ") or not question.endswith("."):
            raise ValueError("Missing lookup key")
        name, day = question.removeprefix("Requested trip: Pier ")[:-1].split(" on ")
        if (
            name not in {p for p, _, _ in records}
            or {p for p, _, _ in records} - set(PIERS)
            or {d for _, d, _ in records} - set(DAYS)
        ):
            raise ValueError("Invalid notice")
        hits = [v for p, d, v in records if (p, d) == (name, day)]
        if len(hits) != {"a": 1, "b": 1, "missing": 0, "conflict": 2}[role] or (
            len(hits) == 2 and len(set(hits)) != 2
        ):
            raise ValueError("Wrong conflict structure")
        expected = (
            (hits[0] if len(set(hits)) == 1 else "unknown")
            if t == "route"
            else ("yes" if len(set(hits)) == 1 else "no")
        )
        stem = (
            "Which direction applies?" if t == "route" else "Is the direction known?"
        ) + " Return just one word from "
        choices = tuple(instruction.removeprefix(stem).removesuffix(".").split(", "))
        if (
            r["expected"] != expected
            or sorted(choices) != sorted(LABELS[t])
            or instruction != stem + ", ".join(choices) + "."
        ):
            raise ValueError("Mislabeled question")
        conditions[t][choices] += 1
        table_id = (w, s, o)
        if by_arm.setdefault(table_id, (table, day)) != (table, day):
            raise ValueError("Changed evidence across queries")
        if o == s == 0 and role in ("a", "b") and t == "route":
            foil_counts[(role, next(v for p, d, v in records if p == name and d != day))] += 1
    if len(foil_counts) != 4 or set(foil_counts.values()) != {WORLD_COUNT // 2}:
        raise ValueError("Unbalanced false cues")
    for t, count in conditions.items():
        if set(count) != set(itertools.permutations(LABELS[t])) or len(set(count.values())) != 1:
            raise ValueError("Unbalanced words")
    for w in range(WORLD_COUNT):
        a, b = by_arm[w, 0, 0], by_arm[w, 1, 0]
        if a[1] != b[1] or sum(x != y for x, y in zip(a[0], b[0], strict=True)) != 2:
            raise ValueError("Wrong swap")
        for s in (0, 1):
            if by_arm[w, s, 0][0][::-1] != by_arm[w, s, 1][0]:
                raise ValueError("Wrong reversal")
    if rows != make_routes():
        raise ValueError("Unexpected design mutation")
    return digest(rows)
