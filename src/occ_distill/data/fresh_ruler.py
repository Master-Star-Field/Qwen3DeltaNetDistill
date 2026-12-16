"""Independent RULER seeds and a separate, paired word-frequency diagnostic."""

import re
import json
import hashlib
from itertools import combinations
from collections import Counter

from occ_distill.runtime.io import sha256

LENGTHS = (4096, 16384, 32768)
BUDGETS = {"niah_multikey_1": 128, "niah_multivalue": 128, "vt": 30, "cwe": 120}
VARIANTS = ("count", "forward", "reverse")
GAPS = (3, 6, 9, 12)
SEEDS = tuple(4482209 + 1741 * i for i in range(12))
PREFIX = "Answer: "


def signature(x):
    return hashlib.sha256(
        json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def read_list(text):
    """The final list is a separate line; demonstration words must be excluded."""
    lines = text.splitlines()
    if len(lines) < 3 or not lines[-2].startswith("1. ") or not lines[-1].startswith("Question:"):
        raise ValueError("Unexpected common-words prompt")
    raw = lines[-2]
    items = re.split(r"(?:^| )(\d+)\. ", raw)
    numbers = [int(x) for x in items[1::2]]
    words = items[2::2]
    if (
        len(words) < 60
        or numbers != list(range(1, len(words) + 1))
        or not all(w.strip() == w and w for w in words)
        or render(words) != raw
    ):
        raise ValueError("Invalid numbering")
    return lines[:-2], words


def render(words):
    return " ".join(f"{i}. {w}" for i, w in enumerate(words, 1))


def variants(row, length, order, encode):
    header, words = read_list(row["input"])
    freq = Counter(words)
    candidates = sorted(row["outputs"])
    if (
        len(set(candidates)) != 10
        or len(candidates) != 10
        or any(freq[w] != 30 for w in candidates)
        or any(n >= 18 for w, n in freq.items() if w not in candidates)
    ):
        raise ValueError("Unexpected base counts")
    possible = [w for w in candidates if re.fullmatch(r"[a-z]+", w)]
    mark = f"cwe-{length}-{row['index']}"
    names = sorted(possible, key=lambda w: signature([mark, w]))
    pair = next(
        ((a, b) for a, b in combinations(names, 2) if len(encode(" " + a)) == len(encode(" " + b))),
        None,
    )
    if pair is None:
        raise ValueError("No matching pair of words")
    a, b = pair
    gap = GAPS[order % len(GAPS)]
    width = len(encode(row["input"]))
    out = []
    for view, (loser, winner) in enumerate(((b, a), (a, b))):
        indices = [i for i, w in enumerate(words) if w == loser]
        updated = words.copy()
        for i in sorted(indices, key=lambda j: signature([mark, loser, j]))[:gap]:
            updated[i] = winner
        hist = Counter(updated)
        if (
            len(words) != len(updated)
            or hist[a] != 30 + gap * (1 - 2 * view)
            or hist[b] != 30 - gap * (1 - 2 * view)
            or not hist[winner] > hist[loser]
            or sum(x != y for x, y in zip(words, updated, strict=True)) != gap
        ):
            raise ValueError("Unequal intervention size")
        context = "\n".join([*header, render(updated)])
        if len(encode(context + "\n" + row["input"].splitlines()[-1])) != width:
            raise ValueError("Mutation changed tokenizer length")
        for kind in VARIANTS:
            u, v = (b, a) if kind == "reverse" else (a, b)
            if kind == "count":
                prompt = (
                    f'How many times does the word "{a}" occur in the last numbered list? '
                    "Give only the integer."
                )
                target = str(hist[a])
            else:
                prompt = (
                    f'Which word occurs more often in the last numbered list, "{u}" or "{v}"? '
                    "Give only the word."
                )
                target = winner
            out.append(
                dict(
                    id=f"{mark}-{view}-{kind}",
                    world=mark,
                    kind=kind,
                    view=view,
                    context_length=length,
                    input=context + "\nQuestion: " + prompt,
                    answer_prefix=PREFIX,
                    target=target,
                    a=a,
                    b=b,
                    first=u,
                    last=v,
                    gap=gap,
                    frequency=hist[a],
                )
            )
    return out


def key(task, row):
    return task, row["answer_prefix"].strip(), tuple(sorted(row["outputs"]))


def originals(path):
    results = set()
    for n in LENGTHS:
        for t in BUDGETS:
            source = path / "ruler" / str(n) / t / "test.jsonl"
            lines = source.read_text(encoding="utf-8").splitlines()
            if len(lines) != 10:
                raise ValueError("Missing original RULER items")
            results.update(key(t, json.loads(row)) for row in lines)
    if len(results) != 85:
        raise ValueError("Prior response keys changed")
    return results


def prepare(folder, old, encode):
    if (
        folder.resolve() != folder
        or (folder / "fresh-inputs.json").resolve() != folder / "fresh-inputs.json"
    ):
        raise ValueError("Noncanonical evaluation source")
    meta = json.loads((folder / "fresh-inputs.json").read_text(encoding="utf-8"))
    if (
        tuple(meta["seeds"]) != SEEDS
        or meta["per_cell"] != 10
        or meta["tasks"] != list(BUDGETS)
        or meta["lengths"] != list(LENGTHS)
        or len(meta["files"]) != 12
        or len(meta["sealed"]) != 120
    ):
        raise ValueError("Wrong fresh input design")
    recent = []
    counter = []
    prior = originals(old)
    seen = set()
    for n in LENGTHS:
        for t, limit in BUDGETS.items():
            name = f"ruler/{n}/{t}/test.jsonl"
            f = folder / name
            if f.resolve() != f or meta["files"].get(name) != sha256(f):
                raise ValueError("RULER file hash mismatch")
            data = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
            if [r["index"] for r in data] != list(range(10)):
                raise ValueError("Bad RULER indexes")
            for r in data:
                identify = key(t, r)
                if identify in seen or identify in prior:
                    raise ValueError("Repeated key and expected outputs")
                seen.add(identify)
                recent.append(
                    dict(
                        id=f"{t}-{n}-{r['index']}",
                        kind=t,
                        view=None,
                        context_length=n,
                        input=r["input"],
                        answer_prefix=r["answer_prefix"],
                        targets=r["outputs"],
                        budget=limit,
                    )
                )
                if t == "cwe":
                    counter.extend(variants(r, n, len(counter) // 6, encode))
    if len(seen) != 120 or len(counter) != 180:
        raise ValueError("Incomplete RULER supplement")
    return meta, recent, counter


def token_lock(meta, recent, counter, render_prompt):
    results = {}
    for section, rows in [("extension", recent), ("frequency", counter)]:
        units = []
        lengths = {}
        for i, r in enumerate(rows):
            ids = render_prompt(r)
            if not 0 < len(ids) <= r["context_length"]:
                raise ValueError("Rendered prompt length outside planned limits")
            h = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            if section == "extension":
                lock = meta["sealed"][i]
                if (
                    lock["task"],
                    lock["context"],
                    lock["index"],
                    lock["tokens"],
                    lock["prompt"],
                ) != (r["kind"], r["context_length"], int(r["id"].rsplit("-", 1)[1]), len(ids), h):
                    raise ValueError("Input rendering mismatch")
            else:
                name = (r["world"], r["kind"])
                if len(ids) != lengths.setdefault(name, len(ids)):
                    raise ValueError("A pair has unequal lengths")
            units.append([r["id"], h, len(ids), signature(r.get("targets", r.get("target")))])
        if len({v[1] for v in units}) != len(rows):
            raise ValueError("Duplicated fresh prompt")
        results[section] = dict(
            rows=len(rows), tokens=sum(x[2] for x in units), sha256=signature(units)
        )
    return results


def strict(row, text, finished):
    if not finished:
        return None
    raw = text.strip()
    if row["kind"] == "count":
        return raw if re.fullmatch(r"0|[1-9]\d{0,6}", raw) else None
    value = raw.casefold()
    return value if value in (row["a"], row["b"]) else None


def paired(rows):
    if len(rows) != 180 or len({r["id"] for r in rows}) != 180:
        raise ValueError("Need every frequency answer")
    index = {(r["world"], r["view"], r["kind"]): r for r in rows}
    keys = sorted({r["world"] for r in rows})
    if len(index) != 180 or len(keys) != 30:
        raise ValueError("Missing or repeated paired condition")
    both = sign = same = full = first = last = partial = stable = 0
    for name in keys:
        exact = [index[name, v, "count"] for v in (0, 1)]
        choices = [index[name, v, k] for v in (0, 1) for k in ("forward", "reverse")]
        predictions = [q["prediction"] for q in exact]
        both += all(r["correct"] for r in exact)
        full += all(r["correct"] for r in choices)
        if None not in predictions:
            sign += int(predictions[0]) > int(predictions[1])
            same += predictions[0] == predictions[1]
        else:
            partial += 1
        for r, q in zip(choices[::2], choices[1::2], strict=True):
            stable += r["prediction"] is not None and r["prediction"] == q["prediction"]
            first += r["prediction"] == r["first"] and q["prediction"] == q["first"]
            last += r["prediction"] == r["last"] and q["prediction"] == q["last"]
    return dict(
        pairs_correct=both,
        increasing=sign,
        same=same,
        incomplete=partial,
        four_choices=full,
        stable_word=stable,
        consistent_first=first,
        consistent_last=last,
        count_correct=sum(int(r["correct"]) for r in rows if r["kind"] == "count"),
        word_correct=sum(int(r["correct"]) for r in rows if r["kind"] != "count"),
        invalid=sum(r["prediction"] is None for r in rows),
    )
