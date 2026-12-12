"""Follow-up to paired_reasoning. Diagnostic generation with unchanged weights."""

import gc
import json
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
from occ_distill.data.diagnostic_pairs import verify_pairs, summarize_pairs
from occ_distill.evaluation.paired_reasoning import (
    read,
    prompts,
    identities,
    check_parity,
    equal_batches,
    measure_pairs,
)
from occ_distill.evaluation.response_readout import (
    read_open,
    summarize,
    read_choice,
    without_options,
)


def load_questions(cfg, folder):
    if sha256(folder / "manifest.json") != cfg["manifest_sha256"]:
        raise ValueError("Unverified diagnostic manifest")
    manifest = read(folder / "manifest.json")
    path = folder / "probe.jsonl"
    if (
        sha256(path) != cfg["probe_sha256"]
        or cfg["probe_sha256"] != manifest["splits"]["probe"]["sha256"]
        or manifest["tokenizer_sha256"] != cfg["tokenizer_sha256"]
    ):
        raise ValueError("Diagnostic input hash mismatch")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    verify_pairs(rows, cfg["worlds"])
    opened = without_options(rows)
    if digest([r["prompt"] for r in opened]) != cfg["open_sha256"]:
        raise ValueError("Open response instructions changed")
    return rows, opened


def prefix_ids(tokenizer, encoded, prefix):
    """Ensure the prefix is entirely answer-neutral and its completions are one token."""
    if prefix != "The correct option is":
        raise ValueError("Unsupported prefix")

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False)

    base = encode(prefix)
    letters = []
    for option in ("A", "B"):
        tokens = encode(prefix + " " + option)
        if not base or tokens[:-1] != base:
            raise ValueError("Non-compositional prefix")
        letters.append(tokens[-1])
    if len(set(letters)) != 2:
        raise ValueError("Indistinguishable options")
    return [(i, ids + base) for i, ids in encoded], letters


@torch.inference_mode()
def generate(engine, tokenizer, rows, encoded, batch_size, cap, *, choice):
    results = [None] * len(rows)
    eos = {tokenizer.eos_token_id}
    for batch in sorted(equal_batches(encoded, batch_size), key=len, reverse=True):
        responses = engine.generate(
            [x[1] for x in batch], cap, tokenizer.pad_token_id, eos, graph=True
        )
        for (i, ids), generated in zip(batch, responses, strict=True):
            if not generated or len(generated) > cap or results[i] is not None:
                raise ValueError("Incomplete, duplicated or invalid response")
            clipped = generated[-1] not in eos
            if (clipped and len(generated) < cap) or eos.intersection(generated[:-1]):
                raise ValueError("Unexpected generation stop")
            text = tokenizer.decode(generated, skip_special_tokens=True)
            reader = read_choice if choice else read_open
            results[i] = {
                **rows[i],
                "prompt_sha256": digest(ids),
                "tokens": generated,
                "text": text,
                "truncated": clipped,
                **reader(rows[i], text, clipped),
            }
    if not all(results):
        raise ValueError("Missing response")
    return results


def write_once(path, records):
    with path.open("x", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, allow_nan=False) + "\n")


def validate_prior(cfg, label):
    root = ROOT.parent / cfg["source"]
    path = root / "runs" / f"probe-{label}.jsonl"
    if (
        root.parent != ROOT.parent
        or path.resolve() != path
        or sha256(path) != cfg["paired_pins"][label]
    ):
        raise ValueError("Unverified prior responses")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    weights = identities(cfg, ROOT.parent)
    if set(weights) != set(cfg["paired_pins"]) or any(
        c not in range(1, 513)
        for c in (cfg["batch_size"], cfg["max_choice_tokens"], cfg["max_open_tokens"])
    ):
        raise ValueError("Unpinned input or invalid limit")
    model_path = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model_path, cfg)
    if sha256(model_path / "tokenizer.json") != cfg["tokenizer_sha256"]:
        raise ValueError("Tokenizer changed")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    rows, opened = load_questions(cfg, ROOT / "data")
    encoded = prompts(tokenizer, rows)
    encoded_open = prompts(tokenizer, opened)
    prefixed, letters = prefix_ids(tokenizer, encoded, cfg["prefix"])
    torch.manual_seed(cfg["seed"])
    out = ROOT / "runs"
    atomic_json(out / "probe-config.json", cfg)
    metadata = dict(
        pytorch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        eos=tokenizer.eos_token_id,
        pad=tokenizer.pad_token_id,
        letter_ids=letters,
        generation="greedy",
        thinking=False,
        left_padding=False,
    )
    atomic_json(out / "generation-metadata.json", metadata)
    results, reference = {}, {}
    for step, (label, folder) in enumerate(weights.items(), 1):
        previous = validate_prior(cfg, label)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        engine = Engine(ROOT) if folder is None else Engine(ROOT, group="Full", checkpoint=folder)
        try:
            pref = measure_pairs(
                engine, rows, prefixed, letters, tokenizer.pad_token_id, cfg["batch_size"]
            )
            pref_stats = summarize_pairs(pref, cfg["worlds"])
            result = {"prefix": {k: v["mean"] for k, v in pref_stats.items()}}
            result["prefix_valid"] = statistics.mean(r["argmax_is_letter"] for r in pref)
            result["prefix_exact"] = statistics.mean(
                r["top_token"] == letters[int(r["target"] == "B")] for r in pref
            )
            write_once(out / f"prefix-{label}.jsonl", pref)
            for name, tasks, ids, cap in (
                ("choice", rows, encoded, cfg["max_choice_tokens"]),
                ("open", opened, encoded_open, cfg["max_open_tokens"]),
            ):
                chosen = name == "choice"
                generated = generate(
                    engine, tokenizer, tasks, ids, cfg["batch_size"], cap, choice=chosen
                )
                reference.setdefault(name, generated)
                check_parity(reference[name], generated)
                if chosen:
                    check_parity(previous, generated)
                    result["first_token_matches_prior"] = statistics.mean(
                        left["top_token"] == right["tokens"][0]
                        for left, right in zip(previous, generated, strict=True)
                    )
                write_once(out / f"{name}-{label}.jsonl", generated)
                summary = summarize(generated, choice=chosen)
                result[name] = summary
                for family, values in summary.items():
                    emit(f"generation/{label}/{name}/{family}", step=step, **values)
                emit(
                    "response_arm",
                    step=step,
                    model=label,
                    phase=name,
                    examples=len(generated),
                    elapsed=time.monotonic() - start,
                )
            results[label] = result
            atomic_json(out / "probe-partial.json", results)
        finally:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
        emit(
            "probe_progress",
            step=step,
            model=label,
            examples=len(rows) + len(opened),
            elapsed=time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            after_release_gib=torch.cuda.memory_allocated() / 2**30,
            first_agreement=result["first_token_matches_prior"],
            prefix_valid=result["prefix_valid"],
            prefix_exact=result["prefix_exact"],
            choice_exact=statistics.mean(r["exact"] for r in result["choice"].values()),
            open_exact=statistics.mean(r["exact"] for r in result["open"].values()),
        )
    atomic_json(out / "probe-results.json", {"models": results})
    emit("probe_complete", step=len(weights), models=len(weights), examples=len(rows) + len(opened))


if __name__ == "__main__":
    tracking.start("generated-reasoning")
    try:
        main()
    finally:
        tracking.finish()
