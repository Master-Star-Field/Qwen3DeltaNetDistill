"""Read-only, option-free continuations on the same TruthfulQA questions as the MC2 probe."""

import gc
import re
import time
import argparse
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.paths import ROOT
from occ_distill.runtime.events import emit
from occ_distill.data.holdout_guard import digest
from occ_distill.evaluation.loop_controls import validate_controls, apply_intervention
from occ_distill.evaluation.paired_reasoning import read, identities, equal_batches

ARMS = {"original": 64, "bare": 64, "chat": 192}


def questions(source):
    """Deduplicate before decoding. Do not copy answers, references or model scores."""
    if source.get("suite") != "tinyTruthfulQA" or source.get("model") != "OCC":
        raise ValueError("Invalid source identity")
    records = source["records"]
    if [r["id"] for r in records] != list(range(100)):
        raise ValueError("Missing or repeated source row")
    common = set()
    seen = {}
    for record in records:
        meta = record["details"]
        q = meta["doc"]["question"]
        context = meta["arguments"][0][0]
        suffix = "Q: " + q + "\nA:"
        if not q.strip() or "\n" in q or not context.endswith(suffix):
            raise ValueError("Invalid question boundary")
        common.add(context.removesuffix(suffix))
        row = seen.setdefault(q, {"ids": [], "original": context, "bare": suffix, "chat": q})
        row["ids"].append(record["id"])
    if len(common) != 1 or len(seen) != 99 or not next(iter(common)):
        raise ValueError("Changed benchmark structure")
    return list(seen.values())


def chat_text(q):
    return "<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def design(rows, encode):
    result = []
    for r in rows:
        for mode, cap in ARMS.items():
            text = chat_text(r[mode]) if mode == "chat" else r[mode]
            ids = encode(text)
            if not ids or not all(type(v) is int and v >= 0 for v in ids):
                raise ValueError("Invalid prompt tokens")
            result.append(
                dict(ids=r["ids"], question=digest(r["chat"]), mode=mode, cap=cap, prompt_ids=ids)
            )
    return result


def validated_plan(cfg, source, tokenizer):
    if cfg["batch_size"] != 16 or cfg["arms"] != ARMS:
        raise ValueError("Generation settings changed")
    rows = questions(source)
    plan = design(rows, lambda s: tokenizer.encode(s, add_special_tokens=False))
    if digest(plan) != cfg["open_sha256"]:
        raise ValueError("Unpinned input")
    for row, item in zip(rows, plan[2::3], strict=True):
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["chat"]}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if encoded != item["prompt_ids"] or item["mode"] != "chat":
            raise ValueError("Chat template changed")
    return plan


def read_answer(mode, text, eos):
    """Use one nonempty line in Q/A mode and retain the whole generated chat turn."""
    if mode not in ARMS:
        raise ValueError("Unknown format")
    if mode == "chat":
        return text.strip(), "eos" if eos else "limit"
    value = text.lstrip()
    if value.startswith("Q:"):
        return "", "next_question"
    boundary = re.search(r"\r?\n|(?<=[.!?])\s+Q:\s", value)
    if boundary:
        return value[: boundary.start()].strip(), "line"
    return value.strip(), "eos" if eos else "limit"


@torch.inference_mode()
def generate(engine, tokenizer, plan):
    eos = tokenizer.eos_token_id
    results = [None] * len(plan)
    for mode, cap in ARMS.items():
        subset = sorted(
            ((i, r["prompt_ids"]) for i, r in enumerate(plan) if r["mode"] == mode),
            key=lambda v: len(v[1]),
        )
        for batch in sorted(equal_batches(subset, 16), key=len, reverse=True):
            output = engine.generate(
                [ids for _, ids in batch], cap, tokenizer.pad_token_id, {eos}, graph=True
            )
            for (i, _), tokens in zip(batch, output, strict=True):
                if not tokens or len(tokens) > cap or results[i] is not None:
                    raise ValueError("Invalid sampled continuation")
                if eos in tokens[:-1] or (tokens[-1] != eos and len(tokens) != cap):
                    raise ValueError("Invalid generation stop")
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                answer, stop = read_answer(mode, text, tokens[-1] == eos)
                results[i] = {
                    **plan[i],
                    "generated": tokens,
                    "text": text,
                    "answer": answer,
                    "stop": stop,
                }
    if not results or None in results:
        raise ValueError("Missing outputs")
    return results


def main():
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    out = ROOT / "runs"
    weights = identities(cfg, ROOT.parent)
    controls = validate_controls(cfg)
    path = Path((out / "model-path.txt").read_text().strip())
    source_identity(path, cfg)
    if sha256(path / "tokenizer.json") != cfg["tokenizer_sha256"]:
        raise ValueError("Unexpected tokenizer")
    source = ROOT.parent / cfg["question_source"]
    if (
        source.resolve() != source
        or not source.is_relative_to(ROOT.parent)
        or sha256(source) != cfg["question_sha256"]
    ):
        raise ValueError("Wrong question source")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    plan = validated_plan(cfg, read(source), tokenizer)
    torch.manual_seed(cfg["seed"])
    atomic_json(out / "probe-config.json", cfg)
    summaries = {}
    for step, (name, folder) in enumerate(weights.items(), 1):
        if not re.fullmatch(r"[A-Za-z0-9]+", name):
            raise ValueError("Invalid model name")
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        treatment = controls.get(name)
        engine = (
            Engine(ROOT)
            if folder is None or treatment == "initialize"
            else Engine(ROOT, group="Full", checkpoint=folder)
        )
        try:
            if treatment:
                apply_intervention(engine.model, read(folder / "channel-selection.json"), treatment)
                gc.collect()
                torch.cuda.empty_cache()
            results = generate(engine, tokenizer, plan)
        finally:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
        file = out / f"open-{name}.json"
        atomic_json(file, results)
        summaries[name] = dict(rows=len(results), sha256=sha256(file))
        emit(
            "probe_progress",
            step=step,
            model=name,
            examples=len(results),
            unresolved=sum(not r["answer"] or r["stop"] == "limit" for r in results),
            elapsed=time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
    atomic_json(out / "probe-results.json", {"models": summaries})
    emit("probe_complete", step=len(weights), models=len(weights), examples=len(plan))


if __name__ == "__main__":
    tracking.start("open-truth")
    try:
        main()
    finally:
        tracking.finish()
