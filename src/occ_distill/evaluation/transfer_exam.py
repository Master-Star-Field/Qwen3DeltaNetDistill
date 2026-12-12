"""Greedy transfer challenge. The generator is never passed a target or a score."""

import re
import json
import hashlib

import torch

from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.paths import ROOT
from occ_distill.data.transfer_exam import make_exam, verify_exam

VARIANTS = ["OCC", "Loop", "RLL", "RLU", "RLM"]
LIMITS = (128, 256, 512)
BATCH = 16


def encode(rows, tokenizer):
    prompts = []
    for row in rows:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not ids or not all(type(v) is int and v >= 0 for v in ids):
            raise ValueError("Invalid input ids")
        prompts.append(ids)
    return prompts


def identity(rows, prompts):
    if len(prompts) != len(rows) or len({tuple(p) for p in prompts}) != len(prompts):
        raise ValueError("Dropped or repeated input")
    return dict(
        **verify_exam(rows),
        tokens=sum(map(len, prompts)),
        batch=BATCH,
        limits=list(LIMITS),
        input_sha256=hashlib.sha256(
            json.dumps(prompts, separators=(",", ":")).encode()
        ).hexdigest(),
    )


@torch.inference_mode()
def generate(engine, tokenizer, prompts):
    order = sorted(range(len(prompts)), key=lambda i: (-len(prompts[i]), i))
    eos = tokenizer.eos_token_id
    output = [None] * len(order)
    for begin in range(0, len(order), BATCH):
        positions = order[begin : begin + BATCH]
        responses = engine.generate(
            [prompts[i] for i in positions], max(LIMITS), tokenizer.pad_token_id, {eos}, graph=True
        )
        for i, tokens in zip(positions, responses, strict=True):
            if (
                not tokens
                or len(tokens) > max(LIMITS)
                or eos in tokens[:-1]
                or (tokens[-1] != eos and len(tokens) != max(LIMITS))
            ):
                raise ValueError("Invalid stop")
            output[i] = dict(
                generated=tokens,
                complete=tokens[-1] == eos,
                text=tokenizer.decode(tokens, skip_special_tokens=True),
            )
    if None in output:
        raise ValueError("Missing completion")
    return output


def classify(text, complete, target):
    if not complete:
        return "limit"
    if text.count("####") != 1:
        return "format"
    value = text.strip().splitlines()[-1].strip()
    match = re.fullmatch(r"#### (-?\d{1,9})", value)
    if match is not None:
        return "right" if int(match.group(1)) == target else "wrong"
    number = re.fullmatch(r"####\s*(-?(?:\d{1,9}|\d{1,3}(?:,\d{3}){1,2}))(?:\.0+)?[.]?", value)
    if number is not None:
        return "cosmetic" if int(number.group(1).replace(",", "")) == target else "wrong_format"
    return "format"


def counts(rows, records):
    metrics = {}
    for n in LIMITS:
        items = [
            classify(x["text"], x["complete"] and len(x["generated"]) <= n, r["target"])
            for x, r in zip(records, rows, strict=True)
        ]
        pairs = sum(a == b == "right" for a, b in zip(items[::2], items[1::2], strict=True))
        metrics[str(n)] = dict(
            exact=items.count("right"),
            joint=pairs,
            cut=items.count("limit"),
            cosmetic=items.count("cosmetic"),
            wrong=items.count("wrong"),
        )
    return metrics


def run(engine, tokenizer, label, cfg):
    if label not in VARIANTS or list(cfg["models"]) != VARIANTS:
        raise ValueError("Unpinned transfer series")
    path = ROOT / f"runs/exam-{label}.json"
    if path.exists():
        raise FileExistsError(path)
    rows = make_exam()
    prompts = encode(rows, tokenizer)
    index = identity(rows, prompts)
    if index != cfg["exam"]:
        raise ValueError("Challenge inputs changed")
    result = generate(engine, tokenizer, prompts)
    engine.release_batch()
    metrics = counts(rows, result)
    atomic_json(
        path,
        dict(model=label, index=index, eos=tokenizer.eos_token_id, results=result, metrics=metrics),
    )
    return metrics
