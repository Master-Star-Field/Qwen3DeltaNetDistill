"""Length diagnostics on one frozen greedy trajectory per tinyGSM8k question.

The GPU code consumes only the verified original arguments. It never uses an
answer or a label to decide whether to decode, stop, change a prompt or score.
Use the separate audit to compare these prefixes with the official experiment.
"""

import gc
import re
import time
import argparse
import statistics
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.paths import ROOT
from occ_distill.runtime.events import emit
from occ_distill.data.holdout_guard import digest
from occ_distill.evaluation.loop_controls import validate_controls, apply_intervention
from occ_distill.evaluation.paired_reasoning import read, identities

LIMITS = (128, 256, 512, 1024)
STOPS = ("Question:", "</s>", "<|im_end|>")
PATTERN = r"#### (\-?[0-9\.\,]+)"
BLOCK = 8


def prompts(source, encode):
    if source.get("suite") != "tinyGSM8k" or source.get("model") != "OCC":
        raise ValueError("Expected the pinned OCC evaluation")
    rows = []
    for i, record in enumerate(source["records"]):
        details = record["details"]
        (args,) = details["arguments"]
        context, opts = args
        if (
            i != record["id"]
            or i != details["doc_id"]
            or not context.endswith("\nAnswer:")
            or opts != dict(until=list(STOPS), do_sample=False, temperature=0.0)
        ):
            raise ValueError("Published completion templates or order changed")
        ids = encode(context)
        if not ids or not all(type(v) is int and v >= 0 for v in ids):
            raise ValueError("Empty or invalid prompt")
        rows.append(dict(id=i, prompt_sha256=digest(context), ids=ids))
    if len(rows) != 100 or len({v["prompt_sha256"] for v in rows}) != 100:
        raise ValueError("Need all 100 independent prompt IDs")
    return rows


def batches(rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Missing or repeated question")
    # Match the harness stable ordering exactly.
    ordered = sorted(rows, key=lambda x: len(x["ids"]))
    return [ordered[i : i + BLOCK] for i in range(0, len(ordered), BLOCK)]


def truncate(raw):
    for marker in STOPS:
        raw = raw.split(marker, 1)[0]
    return raw


def extract(text):
    m = re.search(PATTERN, text)
    return m[1] if m else None


def normalize(text):
    for regex in (",", r"\$", r"(?s).*#### ", r"\.$"):
        text = re.sub(regex, "", text)
    return text.lower()


def prefixes(ids, decode, eos):
    """Treat markers, EOS and a hard token cutoff as distinct observations."""
    if (
        not ids
        or len(ids) > LIMITS[-1]
        or eos in ids[:-1]
        or (len(ids) < LIMITS[-1] and ids[-1] != eos)
        or not all(type(i) is int and i >= 0 for i in ids)
    ):
        raise ValueError("Incomplete or post-EOS continuation")
    results = {}
    for cap in LIMITS:
        part = ids[:cap]
        raw = decode(part)
        text = truncate(raw)
        reason = "stop" if text != raw else "eos" if part[-1] == eos else "budget"
        match = re.search(PATTERN, text)
        results[str(cap)] = dict(
            text=text,
            token_count=len(part),
            stop=reason,
            answer=extract(text),
            answer_at_edge=bool(match and match.end() == len(text) and reason == "budget"),
        )
    return results


def generate(engine, tokenizer, plan):
    proof = {}
    eos = tokenizer.eos_token_id

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=True)

    for i, group in enumerate(batches(plan)):
        seq = engine.generate([r["ids"] for r in group], LIMITS[-1], tokenizer.pad_token_id, {eos})
        for item, ids in zip(group, seq, strict=True):
            proof[item["id"]] = dict(
                id=item["id"],
                prompt_sha256=item["prompt_sha256"],
                prompt_tokens=len(item["ids"]),
                batch=i,
                greedy_ids=ids,
                prefixes=prefixes(ids, decode, eos),
            )
    return [proof[r["id"]] for r in plan]


def main():
    from transformers import AutoTokenizer

    from occ_distill.evaluation import exchange_probe, distractor_probe, arithmetic_transfer
    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    files = identities(cfg, ROOT.parent)
    controls = validate_controls(cfg)
    if cfg["limits"] != list(LIMITS) or cfg["batch"] != BLOCK:
        raise ValueError("Unpinned budget")
    model_path = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model_path, cfg)
    source = ROOT.parent / cfg["question_source"]
    if (
        source.resolve() != source
        or not source.is_relative_to(ROOT.parent)
        or sha256(source) != cfg["question_sha256"]
        or sha256(model_path / "tokenizer.json") != cfg["tokenizer_sha256"]
    ):
        raise ValueError("Input changed")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    plan = prompts(read(source), lambda s: tokenizer.encode(s, add_special_tokens=False))
    if digest(plan) != cfg["design_sha256"]:
        raise ValueError("Unexpected tokenization")
    transfer = cfg["arithmetic_transfer"]
    directory = ROOT.parent / transfer["folder"]
    if directory.parent != ROOT.parent:
        raise ValueError("Unexpected validation root")
    extra = arithmetic_transfer.encode_plan(
        arithmetic_transfer.design(directory, transfer), tokenizer
    )
    if len(extra) != 192:
        raise ValueError("Missing validation contrasts")
    exchange = exchange_probe.encode(exchange_probe.design(directory, transfer), tokenizer)
    if digest(exchange) != transfer["exchange_tokens_sha256"]:
        raise ValueError("Unexpected tokenization for the exchange study")
    interference = distractor_probe.encode(
        distractor_probe.make_plan(), tokenizer, cfg["product_probe"]
    )
    out = ROOT / "runs"
    atomic_json(out / "probe-config.json", cfg)
    torch.set_num_threads(8)
    torch.manual_seed(cfg["seed"])
    results = {}
    for step, (label, folder) in enumerate(files.items(), 1):
        if not re.fullmatch(r"[a-zA-Z0-9]+", label):
            raise ValueError("Invalid experiment label")
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        treatment = controls.get(label)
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
            records = generate(engine, tokenizer, plan)
            config = dict(
                gpu=torch.cuda.get_device_name(),
                pytorch=str(torch.__version__),
                prefill=engine.prefill_tokens,
                eos=tokenizer.eos_token_id,
                pad=tokenizer.pad_token_id,
            )
            path = out / f"lengths-{label}.json"
            atomic_json(path, dict(model=label, environment=config, records=records))
            engine.release_batch()
            observations = arithmetic_transfer.run(engine, tokenizer, extra)
            private = out / f"transfer-{label}.json"
            atomic_json(private, observations)
            engine.release_batch()
            contrast = exchange_probe.run(engine, tokenizer, exchange)
            exchange_file = out / f"exchange-{label}.json"
            atomic_json(exchange_file, contrast)
            engine.release_batch()
            products = arithmetic_transfer.run(engine, tokenizer, interference)
            product_file = out / f"products-{label}.json"
            atomic_json(product_file, products)
            summary = dict(
                products_sha256=sha256(product_file),
                products_rows=len(products),
                exchange_sha256=sha256(exchange_file),
                exchange_rows=len(contrast),
                sha256=sha256(path),
                transfer_sha256=sha256(private),
                transfer_rows=len(observations),
                rows=len(records),
                format={
                    k: statistics.mean(r["prefixes"][k]["answer"] is not None for r in records)
                    for k in map(str, LIMITS)
                },
            )
            results[label] = summary
        finally:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
        emit(
            "probe_progress",
            step=step,
            model=label,
            examples=len(records),
            control_prompts=len(observations),
            exchange_prompts=len(contrast),
            product_prompts=len(products),
            elapsed=time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            parsed_256=summary["format"]["256"],
            parsed_1024=summary["format"]["1024"],
        )
    atomic_json(out / "probe-results.json", dict(models=results, design=cfg["design_sha256"]))
    emit("probe_complete", step=len(files), models=len(files), examples=len(plan))


if __name__ == "__main__":
    tracking.start("answer-budget")
    try:
        main()
    finally:
        tracking.finish()
