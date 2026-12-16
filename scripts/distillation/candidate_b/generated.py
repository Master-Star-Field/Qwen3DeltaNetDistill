"""Independent, exact training tasks. No evaluation code, schemas or IDs are imported."""

import math
import random
import re
from fractions import Fraction

from records import pair

NAMES = (
    "Ari Bea Cal Dina Eda Finn Grace Helen Ivo Jia Kate Lea Mei Noa Owen "
    "Pia Quin Rae Sue Theo Vera Wen Yuna Zara"
).split()
UNITS = (
    "shells badges pencils stamps notebooks magnets blankets lanterns "
    "marbles plants mugs prints posters stickers folders tickets ribbons "
    "books postcards badges coins buttons apples brushes"
).split()
SHOPS = (
    "library market gallery warehouse station workshop festival school "
    "office theater museum refuge park bakery pier hall garden store studio "
    "shelter clinic nursery"
).split()


def fmt(v):
    if isinstance(v, Fraction) and v.denominator != 1:
        return f"{float(v):.2f}".rstrip("0").rstrip(".")
    return str(int(v))


def graph_task(index):
    rng = random.Random(81230000 + index)
    p, z = rng.sample(NAMES, 2)
    place = rng.choice(SHOPS)
    item = rng.choice(UNITS)
    size, batch = rng.randint(7, 90), rng.randint(3, 16)
    n = rng.randint(2, 8)
    root = rng.randrange(4)
    if root == 0:
        question = (
            f"{p} helps at a {place}. There are {batch} crates of {item}, each containing {size}."
        )
        count = size * batch
        work = [f"At first there are {batch} × {size} = {count}."]
    elif root == 1:
        question = f"The {place} had {size} {item}. {z} brought in {batch} more."
        count = size + batch
        work = [f"The total is {size} + {batch} = {count}."]
    elif root == 2:
        question = (
            f"{p} counted {size * batch} {item} split equally among {batch} groups. "
            "Consider just the first group's stock."
        )
        count = size
        work = [f"The first group has {size * batch} / {batch} = {count}."]
    else:
        count = size * batch
        question = (
            f"On each of {batch} days {p} brought {size} {item} to a {place}. "
            "Those deliveries were its entire stock."
        )
        work = [f"The deliveries total {batch} × {size} = {count}."]
    if rng.random() < 0.28:
        question += f" The storeroom is on floor {rng.randint(1, 9)}."
    ops = []
    for _ in range(n - 1):
        v = rng.randint(1, 14)
        action = rng.choice(["add", "pack", "rest", "pct", "sell", "double", "fraction"])
        if count > 50000 and action in ("double", "pack"):
            action = "sell"
        if action == "fraction" and count <= 1:
            action = "add"
        if action == "pct" and count % 5:
            action = "rest"
        if action == "add":
            new = count + v
            q = f"{z} donates {v} more."
            eq = f"{count} + {v}"
        elif action == "pack":
            j = rng.randint(2, 5)
            new = count + j * v
            q = f"Another {j} packs arrive with {v} in each."
            eq = f"{count} + {j} × {v}"
        elif action == "rest":
            k = rng.randint(2, 7)
            new = count - count // k
            q = f"One is given away for every complete set of {k} now in stock."
            eq = f"{count} − floor({count}/{k})"
        elif action == "pct":
            new = count * 4 // 5
            q = "They sell 20% of the current stock."
            eq = f"{count} × 0.8"
        elif action == "sell":
            v = min(v, max(1, count - 1))
            if count <= 1:
                q = "One more arrives."
                new, eq, action = count + 1, f"{count} + 1", "add"
            else:
                new = count - v
                q = f"They sell {v}."
                eq = f"{count} − {v}"
        elif action == "fraction":
            k = rng.randint(2, 5)
            new = count + count // k
            q = f"A donor adds one extra for every complete set of {k} available."
            eq = f"{count} + floor({count}/{k})"
        else:
            new = count * 2
            q = "A donation doubles the current stock."
            eq = f"2 × {count}"
        question += " " + q
        work.append(f"{eq} = {new}.")
        count = new
        ops.append(action)
    suffix = rng.randrange(4)
    if suffix == 0:
        question += f" How many {item} are left?"
        target = str(count)
    elif suffix == 1:
        k = rng.randint(2, 10)
        question += f" How many full boxes of {k} {item} can they fill now?"
        target = str(count // k)
        work.append(f"Complete boxes = floor({count}/{k}) = {target}.")
    elif suffix == 2:
        rate = rng.choice([25, 50, 75, 125, 150, 250, 300])
        question += (
            f" If sold for {rate} cents each, how many dollars is the remaining stock worth?"
        )
        target = fmt(Fraction(count * rate, 100))
        work.append(f"In dollars that is {count} × {rate} / 100 = {target}.")
    else:
        k = rng.randint(2, 8)
        question += (
            f" After packing as many boxes of {k} as possible, how many {item} are unpacked?"
        )
        target = str(count % k)
        work.append(f"The remainder of {count} divided by {k} is {target}.")
    family = f"graph-{root}-{'-'.join(ops)}-{suffix}"
    answer = " ".join(work)
    mode = index % 5
    if mode < 2:
        answer += "\n#### " + target
    elif mode == 2:
        answer += r" Therefore \(\boxed{" + target + r"}\)."
    else:
        answer += "\nFinal answer: " + target
    assert target in answer[-48:]
    return family, question, answer, target, mode


def arithmetic(s):
    for i in range(34000):
        fam, q, a, t, mode = graph_task(i)
        # Raw completion and chat coexist, without copying any few-shot examples.
        s.qa(
            i,
            fam,
            q,
            a,
            raw=("Question: " + q + "\nAnswer:", " " + a) if mode < 2 else None,
            tag=("number_hash" if mode < 2 else "number_box" if mode == 2 else "number"),
            verified=True,
            answer_max=240,
            extra={"answer": t},
        )
        if s.stats["tokens"] >= 5050000:
            break


def dm(s):
    data = []
    for j in range(12):
        lines = (s.root / "raw" / f"dm{j}.txt").read_text("utf8", errors="strict").splitlines()[:-1]
        data.extend((j, i // 2, lines[i], lines[i + 1]) for i in range(0, len(lines) - 1, 2))
    random.Random(8123).shuffle(data)
    for j, i, q, a in data:
        if not q.strip() or not a.strip() or len(a) > 50 or "?" in a:
            continue
        family = f"dm/{j}/" + re.sub(r"\b[a-z]\b", "v", re.sub(r"[-+]?\d+(\.\d+)?", "n", q.lower()))
        # Authentic short targets, with an independent check where unambiguous.
        nums = [int(x) for x in re.findall(r"-?\d+", q)]
        explanation = None
        if len(nums) == 2 and j in (1, 4, 5, 6, 10):
            x, y = nums
            checks = {
                1: lambda x, y: Fraction(x, y),
                4: lambda x, y: x % y,
                5: lambda x, y: x * y,
                6: lambda x, y: math.gcd(x, y),
                10: lambda x, y: math.lcm(x, y),
            }
            try:
                if Fraction(a) != checks[j](x, y):
                    continue
                operation = {
                    1: f"{x} / ({y})",
                    4: f"{x} mod {y}",
                    5: f"{x} × ({y})",
                    6: f"gcd({x}, {y})",
                    10: f"lcm({x}, {y})",
                }[j]
                explanation = f"{operation} = {a}.\n#### {a}"
            except (ValueError, ZeroDivisionError):
                continue
        text = explanation if explanation and i % 2 == 0 else a
        s.qa(f"{j}/{i}", family, q, text, tag=f"deepmind_{j}", verified=True, min_len=12)
        if s.stats["tokens"] >= 2050000:
            break


SERVICES = [
    ("library", "book", "shelf"),
    ("parcel", "parcel", "delivery zone"),
    ("venue", "hall", "capacity"),
    ("festival", "performance", "starting time"),
    ("museum", "piece", "gallery"),
    ("transit", "station", "platform"),
    ("rail", "train", "departure gate"),
    ("campus", "course", "instructor"),
    ("courier", "shipment", "estimated arrival"),
    ("theater", "show", "available seats"),
    ("warehouse", "bin", "stock count"),
    ("journal", "article", "author"),
    ("bakery", "recipe", "baking time"),
    ("studio", "project", "owner"),
    ("parks", "trail", "length"),
    ("cafe", "drink", "price"),
    ("botany", "plant", "watering interval"),
    ("sports", "team", "next match"),
    ("camp", "activity", "meeting point"),
    ("club", "event", "date"),
    ("art", "exhibit", "opening hours"),
    ("music", "album", "producer"),
    ("city", "bus", "final destination"),
    ("archive", "volume", "publication year"),
]


def api(name, obj, field):
    return dict(
        type="function",
        function=dict(
            name=name,
            description=f"Return the current {field} for a {obj}.",
            parameters=dict(
                type="object",
                properties=dict(
                    code=dict(type="string", description=f"Reference code of the {obj}.")
                ),
                required=["code"],
            ),
        ),
    )


def action(i, contrast):
    rng = random.Random(332211 + i // 4 if contrast else 982811 + i)
    kind, item, field = rng.choice(SERVICES)
    group = rng.choice(
        ["public", "local", "atlas", "north", "west", "main", "blue", "fast", "ledger", "civic"]
    )
    name = f"{group}_{kind}_{rng.choice(['lookup', 'get', 'show'])}"
    family = group + "_" + kind
    n = 1 if contrast else rng.choices([2, 3, 4, 5, 6, 7, 8], weights=[32, 28, 20, 12, 4, 2, 2])[0]
    ids = [f"{kind[:2].upper()}-{n}" for n in rng.sample(range(101, 99000), n)]
    distractors = []
    otherfield = rng.choice(["entry date", "category", "record summary", "public notes"])
    distractors.append(api(name + "_info", item, otherfield))
    if rng.random() < 0.55:
        distractors.append(api(name + "_area", item, "storage location"))
    fn = api(name, item, field)
    tools = [fn, *distractors]
    mode = i % 4 if contrast else 0
    if mode == 0:
        if n == 1:
            q = f"Please look up the {field} for {item} {ids[0]}."
        else:
            q = (
                rng.choice(
                    [
                        f"Find the {field} for each {item} in this list: ",
                        f"I need the {field} of every one of these records, in order. "
                        f"The {item} codes are ",
                        f"Look up each {item}'s {field}. Here are all the codes: ",
                    ]
                )
                + ", ".join(ids)
                + "."
            )
        calls = [
            dict(type="function", function=dict(name=name, arguments={"code": v})) for v in ids
        ]
        if len(set(ids)) != n or sorted(
            c["function"]["arguments"]["code"] for c in calls
        ) != sorted(ids):
            raise ValueError("incomplete repeated action")
        m = dict(role="assistant", content="", tool_calls=calls)
        typ = f"calls_{n}"
    elif mode == 1:
        q = f"Please look up the {field} for my {item}."
        m = dict(role="assistant", content=f"What is the reference code for your {item}?")
        typ = "missing_code"
    elif mode == 2:
        tools = distractors
        q = f"Please look up the {field} for {item} {ids[0]}."
        m = dict(
            role="assistant",
            content=f"The available records do not provide the {field}. I cannot verify it.",
        )
        typ = "missing_function"
    else:
        note, other = rng.sample(["confirmed", "pending", "ready", "in review", "delayed"], 2)
        q = (
            f"My printed list shows {item} {ids[0]} as '{note}', "
            f"and a second one as '{other}'. What does the first entry say? Use only this note."
        )
        m = dict(role="assistant", content=note.capitalize() + ".")
        typ = "no_call"
    rng.shuffle(tools)
    return family, [dict(role="user", content=q), m], tools, typ


def tools_corpus(s):
    for i in range(11000):
        fam, msgs, tools, tag = action(i, s.name == "contrast")
        s.put(i, fam, msgs, tools=tools, verified=True, tag=tag, anchors=["api-prefix:" + fam])
        if s.stats["tokens"] > (2050000 if s.name == "contrast" else 3900000):
            break


def long_example(s, i, target):
    """Stable records, revisions and joins. No benchmark generators or benchmark seeds."""
    rng = random.Random(812310000 + i + 100000 * (s.name == "history"))
    name, obj, field = rng.choice(SERVICES)
    scenario = rng.randrange(25)
    style = rng.choice([0, 1, 2])
    family = f"{s.name}-{name}-{scenario}-{style}"
    service = f"{name.title()} desk {scenario + 1}"
    key = f"{name.upper()}-{rng.randrange(10000, 90000)}"
    count = target // 13
    codes = [
        f"{name.upper()}-{j}"
        for j in rng.sample(range(10000, 90000), count + 10)
        if f"{name.upper()}-{j}" != key
    ]

    def value():
        return (
            rng.choice("azure silver gold maroon tan teal willow maple pine lake".split())
            + f"/{rng.randrange(100000, 999999)}"
        )

    values = [value() for _ in codes]
    if s.name == "history":
        head = (
            f"Notes from {service}. Changes below supersede earlier entries for the same {obj}.\n"
        )
        query = f"Give only the latest confirmed reference for {obj} {key}."
        if style == 1:
            query = (
                "Someone cited an earlier version. "
                f"Which reference now applies to {key}? Reply with the exact value."
            )
        elif style == 2:
            query = f"Return the initial reference for {key}, before revisions. Value only."
        old, new = value(), value()
        answer = old if style == 2 else new
        events = [f"{p} now has reference {v}.\n" for p, v in zip(codes, values, strict=True)]
        active = [
            f"At registration, the reference for {key} was {old}.\n",
            f"Correction: replace the reference for {key} with {new}.\n",
        ]
    else:
        head = (
            f"{service} audit. Each row links a {obj} code to a desk record. "
            "Keep exact spellings.\n"
        )
        events = [f"{c} maps to {v}.\n" for c, v in zip(codes, values, strict=True)]
        if style == 0:
            ptr = "aux-" + value()
            answer = value()
            active = [
                f"{key} is indexed by {ptr}.\n",
                f"The final record indexed by {ptr} is {answer}.\n",
            ]
            query = f"Resolve both links starting from {key} and return only the final record."
        elif style == 1:
            keys = [key, *codes[-2:]]
            results = [value() for _ in keys]
            active = [f"{u} maps to {v}.\n" for u, v in zip(keys, results, strict=True)]
            query = (
                "Give the matching desk records in this order, separated by commas: "
                + ", ".join(keys)
                + "."
            )
            answer = ", ".join(results)
        else:
            n = rng.randint(3, 11)
            active = [f"{key} recorded a confirmed arrival in unit {j + 1}.\n" for j in range(n)]
            query = f"How many confirmed arrivals were recorded for {key}? Give a number only."
            answer = str(n)
    # The template and target are included in the hard cap. No partial event.
    base = head + "\n" + query
    estimate = (
        len(
            s.encode(
                s.tpl.render(
                    messages=pair(base, answer),
                    tools=None,
                    enable_thinking=False,
                    add_generation_prompt=False,
                )
            )
        )
        + len(s.encode("".join(active)))
        + 20
    )
    prefix = events[:60]
    n = min(
        len(events) - 3, int((target - estimate) * len(prefix) / len(s.encode("".join(prefix))))
    )
    n = max(3, n)
    positions = sorted(rng.random() for _ in active)
    for _ in range(6):
        doc = events[:n]
        for j, (p, v) in enumerate(zip(positions, active, strict=True)):
            doc.insert(int(n * p) + j, v)
        text = head + "".join(doc) + "\n" + query
        actual = len(s.encode(text)) + len(s.encode(answer)) + 22
        if target - 100 <= actual <= target - 6:
            break
        n = min(len(events) - 3, max(3, n + round((target - 28 - actual) / 14)))
    return s.qa(
        i,
        family,
        text,
        answer,
        limit=target,
        verified=True,
        semantic=query,
        tag=s.name + "_" + str(style),
        extra=dict(target=target, answer=answer, positions=positions),
        min_len=int(target * 0.95),
    )


def generate(s):
    if s.name == "graph":
        return arithmetic(s)
    if s.name == "dm":
        return dm(s)
    if s.name in ("repeat", "contrast"):
        return tools_corpus(s)
    if s.name not in ("history", "memory"):
        raise ValueError(s.name)
    for k, (length, n) in enumerate([(8192, 80), (16384, 42), (32768, 42), (2048, 340)]):
        for i in range(n):
            long_example(s, i + k * 10000, length)
