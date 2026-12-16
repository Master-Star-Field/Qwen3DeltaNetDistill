"""Fresh, evaluation-only word problems with paired changes to the given information.

Each problem is a new scenario. No development questions, official prompts,
demonstrations, identifiers or target strings are used to generate the bank.
"""

import json
import random
import hashlib

SEED = 2111073
WORLDS = 96
FAMILIES = ("assembly", "capacity", "inventory")
SUFFIX = "\nKeep the work brief. Put the final integer on a new line after #### and a space."


def make_exam():
    rng = random.Random(SEED)
    output = []
    for family in FAMILIES:
        seen = set()
        for i in range(WORLDS):
            while True:
                x, y = rng.sample(range(3, 10), 2)
                n, z = rng.sample(range(11, 30), 2)
                signature = min(x, y), max(x, y), n, z
                if signature in seen:
                    continue
                total = y * n + z
                if family == "capacity" and total % x == 0:
                    continue
                if family == "inventory" and y * n <= z + x:
                    continue
                break
            seen.add(signature)
            for view in (0, 1):
                if family == "assembly":
                    a, b = (x, y) if view == 0 else (y, x)
                    prompt = (
                        f"A lantern needs {a} glass panes. A stand needs {b} lanterns. "
                        f"A designer orders {n} complete stands and {z} extra lanterns. "
                        "How many glass panes are required for the entire order?"
                    )
                    answer = a * (b * n + z)
                elif family == "capacity":
                    a, b = x, y
                    query = (
                        "What is the smallest number of sheets needed to display all the prints?"
                        if view == 0
                        else "What is the largest number of sheets that can be filled completely?"
                    )
                    prompt = (
                        f"A photographer made {n} sets of {y} prints and {z} extra prints. "
                        f"A display sheet has slots for {x} prints. "
                        f"Prints can be rearranged freely. {query}"
                    )
                    answer = total // x + int(view == 0)
                else:
                    a, b = x, y
                    action = "receives" if view == 0 else "ships"
                    prompt = (
                        f"A depot starts with {n} racks holding {y} hard drives each. "
                        f"It {action} {z} additional drives and then scraps {x} drives. "
                        "How many drives are in the depot at the end?"
                    )
                    answer = n * y + z * (1 - 2 * view) - x
                output.append(
                    dict(
                        family=family,
                        world=i,
                        view=view,
                        prompt=prompt + SUFFIX,
                        target=answer,
                        operands=[a, b, n, z],
                    )
                )
    return output


def verify_exam(rows):
    if len(rows) != 2 * WORLDS * len(FAMILIES) or len({r["prompt"] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated question")
    keys = [(r["family"], r["world"], r["view"]) for r in rows]
    if keys != [(f, i, v) for f in FAMILIES for i in range(WORLDS) for v in (0, 1)]:
        raise ValueError("Changed order or missing pair")
    import re

    for p, q in zip(rows[::2], rows[1::2], strict=True):
        if p["target"] == q["target"] or sorted(p["operands"]) != sorted(q["operands"]):
            raise ValueError("Not a matched pair")
        for r in (p, q):
            text = r["prompt"]
            if not text.endswith(SUFFIX) or not text.isascii():
                raise ValueError("The fixed answer instruction changed")
            values = [int(t) for t in re.findall(r"\d+", text)]
            a, b, n, z = r["operands"]
            if r["family"] == "assembly":
                if values != [a, b, n, z]:
                    raise ValueError("Invalid component counts")
                target = n * a * b + z * a
            elif r["family"] == "capacity":
                if values != [n, b, z, a] or (n * b + z) % a == 0:
                    raise ValueError("Invalid capacity query")
                total = n * b + z
                if ("smallest" in text) != (r["view"] == 0):
                    raise ValueError("Wrong bound")
                target = next(t for t in range(1, total + 1) if t * a >= total) - r["view"]
            else:
                if values != [n, b, z, a] or ("receives" in text) != (r["view"] == 0):
                    raise ValueError("Invalid inventory direction")
                target = sum([b] * n) - a + (z if "receives" in text else -z)
            if type(r["target"]) is not int or target != r["target"] or target <= 0:
                raise ValueError("Label mismatch")
    digest = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return dict(seed=SEED, worlds=WORLDS * len(FAMILIES), prompts=len(rows), sha256=digest)
