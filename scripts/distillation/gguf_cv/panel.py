"""Fixed zero-shot choice probes from previously archived OCC inputs, never baseline scores."""

import hashlib
import json
from pathlib import Path

TINY = {
    "tinyArc": "3bccf11eba5c1806533344ce2131d19ec688e14c26f933e17a7cfa4f51132b61",
    "tinyMMLU": "cd0c4a919b0345dc1c4f0c7f99bc6ff343af8b5c2ad74ef051a8034aa6a84faa",
    "tinyWinogrande": "2e960471c3f756da4ff6bf786caf938345bf67a9e51a180ca1680810db9d9858",
}
PANEL = "445ec02c16fbaaab71e564b316ee777891ee44981cf1906e3448c69b615d83f6"
LETTERS = "ABCDE"
SEED = "occ-cv-20261220-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path: Path, sig):
    b = path.read_bytes()
    if digest(b) != sig:
        raise ValueError(f"changed source: {path.name}")
    return json.loads(b)


def source(tiny, archive):
    for suite, sig in TINY.items():
        doc = read(tiny / (suite + ".json"), sig)
        for rec in doc["records"]:
            d = rec["details"]["doc"]
            if suite == "tinyArc":
                q, answers, label = (
                    d["question"],
                    d["choices"]["text"],
                    d["choices"]["label"].index(d["answerKey"]),
                )
            elif suite == "tinyMMLU":
                q, answers, label = d["question"], d["choices"], int(d["answer"])
            else:
                q = "Fill in the blank: " + d["sentence"]
                answers, label = [d["option1"], d["option2"]], int(d["answer"]) - 1
            yield suite, str(rec["id"]), q, answers, label
    signatures = read(archive / "panel.json", PANEL)["files"]

    def fetch(fn):
        return read(archive / fn, signatures[fn])

    for d in fetch("transfer.json"):
        q = (d["context"].strip() + "\n\n" + d["question"].strip()).strip()
        yield d["dataset"], d["id"], q, d["options"], int(d["target"])
    answers = fetch("matrix-rubric.json")
    for k, d in fetch("matrix-inputs.json").items():
        if not k.startswith("bfcl_multiple_"):
            continue
        tools = [tool["name"] for tool in d["tools"]]
        labels = [digest(json.dumps(t).encode()) for t in tools]
        correct = answers[k]["expected"][0]["name"]
        if labels.count(correct) != 1:
            raise ValueError("tool label")
        yield (
            "BFCL-tool",
            k,
            "Select the tool for this request: " + d["question"],
            tools,
            labels.index(correct),
        )


def arrange(rows):
    groups = {}
    seen = set()
    for task, idx, question, options, label in rows:
        identity = f"{task}/{idx}"
        if identity in seen or not 0 <= label < len(options) <= len(LETTERS) or len(options) < 2:
            raise ValueError("duplicate or invalid source")
        seen.add(identity)
        opts = "\n".join(
            f"{letter}. {text}" for letter, text in zip(LETTERS, options, strict=False)
        )
        text = f"Question: {question.strip()}\n{opts}\nAnswer:"
        key = digest((SEED + identity).encode())
        groups.setdefault(task, []).append(
            dict(uid=identity, task=task, text=text, n=len(options), gold=label, key=key)
        )
    for group in groups.values():
        group.sort(key=lambda row: row["key"])
    return groups


def prepare(engine, tiny, archive, n_screen, n_test, limit):
    groups = arrange(source(tiny, archive))
    if len(groups) != 6:
        raise ValueError("unexpected tasks")
    targets = []
    for letter in LETTERS:
        t = engine.tokens(" " + letter)
        if len(t) != 1:
            raise ValueError("multi-token label")
        targets.append(int(t[0]))
    out = {}
    for task, group in sorted(groups.items()):
        accepted = []
        for r in group:
            ids = engine.tokens(r["text"]).tolist()
            if len(ids) > limit:
                continue
            for index in range(r["n"]):
                combined = engine.tokens(r["text"] + " " + LETTERS[index]).tolist()
                if combined != ids + [targets[index]]:
                    raise ValueError("unstable token boundary")
            accepted.append(
                {
                    **{k: v for k, v in r.items() if k not in ("text", "key")},
                    "tokens": ids,
                    "choice_tokens": targets[: r["n"]],
                    "prompt_sha256": digest(r["text"].encode()),
                }
            )
            if len(accepted) == n_screen + n_test:
                break
        if len(accepted) != n_screen + n_test:
            raise ValueError(f"insufficient questions: {task}")
        out[task] = accepted
    rows = [r for block in zip(*out.values(), strict=True) for r in block]
    if len({r["prompt_sha256"] for r in rows}) != len(rows):
        raise ValueError("overlapping questions")
    return {"screen": rows[: 6 * n_screen], "holdout": rows[6 * n_screen :]}
