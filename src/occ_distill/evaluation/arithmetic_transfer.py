"""Evaluation-only separation of planning, contextual arithmetic and bare arithmetic.

This auxiliary probe never reads official benchmark labels. Its source is the
sealed policy_dev partition and all variants are run for every held-out prompt.
Only the text of the question is used to form expressions and intermediate values.
"""

import re
import json
from collections import Counter

from occ_distill.runtime.io import sha256
from occ_distill.data.holdout_guard import digest

ARMS = ("story", "plan", "partial", "bare_last", "context_product", "bare_product")
SUFFIX = "Use at most two short calculations. End with #### and the number."
FORMAT = "Give only the integer after ####. Do not include an explanation."
CAP = 20


def plan_item(task):
    if (
        task["kind"] != "math"
        or task["split"] != "policy_dev"
        or digest(task["prompt"]) != task["id"]
    ):
        raise ValueError("Frozen arithmetic development items only")
    intro, question, tail = task["prompt"].splitlines()
    if intro != "The night report." or tail != SUFFIX:
        raise ValueError("Unexpected held-out template")
    a, b, c, d = map(int, re.findall(r"\d+", question))
    if min(a, b, c, d) <= 0:
        raise ValueError("Need positive operands")
    if task["family"] == "round_up":
        product = f"{a} * {b}"
        formula = f"ceil(({product} + {c}) / {d})"
        partial = f"ceil({a * b + c} / {d})"
        definition = " Here ceil means round up to the nearest integer."
    elif task["family"] == "exchange":
        product = f"{b} * {c}"
        formula = f"{a} * ({product} + {d})"
        partial = f"{a} * {b * c + d}"
        definition = ""
    else:
        raise ValueError("Unsealed problem type")
    body = f"{intro}\n{question}\n"
    prompts = dict(
        story=body,
        plan=body + f"Evaluate this expression for the answer: {formula}.{definition}\n",
        partial=body + f"Evaluate this expression for the answer: {partial}.{definition}\n",
        bare_last=f"Evaluate this expression: {partial}.{definition}\n",
        context_product=body
        + f"Instead of the final answer, give just this intermediate product: {product}.\n",
        bare_product=f"Evaluate this product: {product}.\n",
    )
    return dict(
        id=task["id"], family=task["family"], inputs={k: s + FORMAT for k, s in prompts.items()}
    )


def design(folder, cfg):
    if folder.resolve() != folder or not folder.is_dir():
        raise ValueError("Unsafe transfer input directory")
    for f in ("manifest.json", "policy_dev.jsonl"):
        p = folder / f
        if p.resolve() != p or sha256(p) != cfg[f]:
            raise ValueError(f"Unverified transfer file {f}")
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["splits"]["policy_dev"]["sha256"] != cfg["policy_dev.jsonl"]:
        raise ValueError("Wrong validation split")
    tasks = [json.loads(line) for line in (folder / "policy_dev.jsonl").read_text().splitlines()]
    result = [plan_item(t) for t in tasks if t["kind"] == "math"]
    counts = Counter(r["family"] for r in result)
    if (
        len(tasks) != 48
        or len({r["id"] for r in result}) != 32
        or counts != {"round_up": 16, "exchange": 16}
        or digest(result) != cfg["design_sha256"]
    ):
        raise ValueError("Unexpected intervention design")
    return result


def parse(text):
    """Report one entire number and a separate, less strict first-number readout."""
    match = re.match(r"^\s*(-?(?:[1-9]\d{0,2}(?:,\d{3})+|0|[1-9]\d*))(?![\d,]|\.\d)", text)
    first = int(match[1].replace(",", "")) if match and len(match[1]) < 17 else None
    strict = first if first is not None and re.fullmatch(r"\.?\s*", text[match.end() :]) else None
    return dict(first=first, strict=strict)


def encode_plan(plan, tokenizer):
    marker = tokenizer.encode("####", add_special_tokens=False)
    if not marker or tokenizer.decode(marker) != "####":
        raise ValueError("Unverified marker")
    items = []
    for row in plan:
        if set(row["inputs"]) != set(ARMS):
            raise ValueError("Missing or repeated intervention")
        for arm in ARMS:
            prompt = row["inputs"][arm]
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            items.append(dict(id=row["id"], family=row["family"], arm=arm, prompt_ids=ids + marker))
    return sorted(items, key=lambda r: len(r["prompt_ids"]))


def run(engine, tokenizer, items):
    results = []
    for i in range(0, len(items), 16):
        batch = items[i : i + 16]
        generated = engine.generate(
            [r["prompt_ids"] for r in batch], CAP, tokenizer.pad_token_id, {tokenizer.eos_token_id}
        )
        for row, ids in zip(batch, generated, strict=True):
            if (
                not ids
                or len(ids) > CAP
                or tokenizer.eos_token_id in ids[:-1]
                or (len(ids) != CAP and ids[-1] != tokenizer.eos_token_id)
            ):
                raise ValueError("Invalid arithmetic completion")
            cut = ids[-1] != tokenizer.eos_token_id
            text = tokenizer.decode(ids, skip_special_tokens=True)
            numbers = parse(text)
            if cut:
                numbers["strict"] = None
            results.append({**row, "generated_ids": ids, "cut": cut, "response": text, **numbers})
    return results
