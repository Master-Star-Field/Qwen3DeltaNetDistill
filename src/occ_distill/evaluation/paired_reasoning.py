"""Blinded two-option evidence swaps, conditioned and scored on equal-length actions.

This is an explanatory control only. Nothing here selects weights or depth.
"""

import gc
import json
import math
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
from occ_distill.data.diagnostic_pairs import FAMILIES, verify_pairs, summarize_pairs
from occ_distill.evaluation.loop_controls import validate_controls, apply_intervention


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def identities(config, series):
    identities = {}
    for name, spec in config["models"].items():
        if name == "OCC":
            if spec is not None:
                raise ValueError("OCC requires the original weights")
            identities[name] = None
            continue
        folder = series / spec["folder"]
        if (
            not folder.is_relative_to(series)
            or folder.resolve() != folder
            or not (folder / "READY").exists()
        ):
            raise ValueError("Unsafe or incomplete model source")
        for file in ("training.pt", "channel-selection.json"):
            if (folder / file).resolve() != folder / file or sha256(folder / file) != spec[file]:
                raise ValueError(f"{name} {file} identity mismatch")
        metadata = read(folder / "channel-selection.json")
        if metadata["active_groups"] != config["active_groups"]:
            raise ValueError("Group intervention changed")
        if metadata["variant"] not in ("wrr", "loop_delta"):
            raise ValueError("Unexpected hybrid type")
        identities[name] = folder
    if len(identities) < 2 or "OCC" not in identities:
        raise ValueError("Need a reference and at least one student")
    return identities


def action_ids(tokenizer):
    values = [tokenizer.encode(letter, add_special_tokens=False) for letter in ("A", "B")]
    if any(len(x) != 1 for x in values) or values[0] == values[1]:
        raise ValueError("Both choices must be distinct single tokens")
    return [v[0] for v in values]


def prompts(tokenizer, rows):
    result = []
    for i, r in enumerate(rows):
        if r["split"] != "diagnostic":
            raise ValueError("Mixed data sources")
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": r["prompt"]}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        result.append((i, ids))
    # Stable equal-length bucketing, no left padding or pad-dependent recurrence.
    return sorted(result, key=lambda p: len(p[1]))


def equal_batches(inputs, limit):
    if limit <= 0:
        raise ValueError("Batch size must be positive")
    group = []
    for item in inputs:
        if group and (len(group) == limit or len(group[0][1]) != len(item[1])):
            yield group
            group = []
        group.append(item)
    if group:
        yield group


@torch.inference_mode()
def measure_pairs(engine, rows, encoded, letters, pad, batch_size):
    results = [None] * len(rows)
    device = engine.model.embed_tokens.weight.device
    choices = torch.tensor(letters, device=device)
    # Engine state has a fixed batch dimension. Processing equal-size groups
    # consecutively avoids repeated CUDA graph and cache allocation.
    for batch in sorted(equal_batches(encoded, batch_size), key=len, reverse=True):
        ids = [t[1] for t in batch]
        logits = engine.prefill(ids, 1, pad).float()
        restricted = logits.index_select(1, choices)
        pa = restricted.softmax(-1)[:, 0]
        mass = (restricted.logsumexp(-1) - logits.logsumexp(-1)).exp()
        top = logits.argmax(-1)
        values = torch.cat((restricted, pa[:, None], mass[:, None]), dim=1).tolist()
        for (i, prompt), result, preferred in zip(batch, values, top.tolist(), strict=True):
            left, right, p, m = result
            if not all(map(math.isfinite, result)) or not 0 <= m <= 1.00001:
                raise ValueError("Invalid next-token distribution")
            if results[i] is not None:
                raise ValueError("Repeated probe result")
            results[i] = {
                **rows[i],
                "prompt_sha256": digest(prompt),
                "logit_a": left,
                "logit_b": right,
                "p_a": p,
                "letter_mass": m,
                "top_token": preferred,
                "argmax_is_letter": preferred in letters,
            }
    if not all(results):
        raise ValueError("Missing intervention results")
    return results


def check_parity(a, b):
    if [(r["id"], r["prompt_sha256"]) for r in a] != [(r["id"], r["prompt_sha256"]) for r in b]:
        raise ValueError("Unpaired conditions")


def paired_worlds(reference, student):
    from random import Random

    rng = Random(6203)
    result = {}
    for family in FAMILIES:
        baseline = reference[family]["worlds"]
        other = student[family]["worlds"]
        if [r["world"] for r in baseline] != [r["world"] for r in other]:
            raise ValueError("Unpaired worlds")
        values = [
            100 * (right["both_correct"] - left["both_correct"])
            for left, right in zip(baseline, other, strict=True)
        ]
        draws = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(5000))
        result[family] = dict(
            change_pp=statistics.mean(values),
            ci=[draws[125], draws[4874]],
            gains=values.count(100.0),
            losses=values.count(-100.0),
        )
    return result


def main():
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity
    from occ_distill.evaluation.allocator_probe import snapshot, enable_trace, trace_batches

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    args = parser.parse_args()
    cfg = read(args.profile)
    weights = identities(cfg, ROOT.parent)
    controls = validate_controls(cfg)
    model_path = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model_path, cfg)
    if sha256(model_path / "tokenizer.json") != cfg["tokenizer_sha256"]:
        raise ValueError("Tokenizer changed")
    path = ROOT / "data/probe.jsonl"
    manifest_path = ROOT / "data/manifest.json"
    if sha256(manifest_path) != cfg["manifest_sha256"]:
        raise ValueError("Unverified diagnostic manifest")
    manifest = read(manifest_path)
    if (
        sha256(path) != cfg["probe_sha256"]
        or cfg["probe_sha256"] != manifest["splits"]["probe"]["sha256"]
        or manifest["tokenizer_sha256"] != cfg["tokenizer_sha256"]
        or manifest["worlds"] != cfg["worlds"]
    ):
        raise ValueError("Diagnostic input hash mismatch")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    verify_pairs(rows, cfg["worlds"])
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    encoded = prompts(tokenizer, rows)
    letters = action_ids(tokenizer)
    torch.manual_seed(cfg["seed"])
    records = {}
    out = ROOT / "runs"
    atomic_json(out / "probe-config.json", cfg)
    retention = {}
    first = None
    for step, (label, folder) in enumerate(weights.items(), 1):
        gc.collect()
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
        if label == "OCC":
            retention["trace"] = enable_trace(True)
            retention["before"] = snapshot()
        started = time.monotonic()
        mode = controls.get(label)
        initial = folder is None or mode == "initialize"
        engine = Engine(ROOT) if initial else Engine(ROOT, group="Full", checkpoint=folder)
        intervention = None
        if mode:
            intervention = apply_intervention(
                engine.model, read(folder / "channel-selection.json"), mode
            )
            gc.collect()
            torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        results = measure_pairs(
            engine, rows, encoded, letters, tokenizer.pad_token_id, cfg["batch_size"]
        )
        if first is None:
            first = results
        check_parity(first, results)
        peak = torch.cuda.max_memory_allocated()
        if label == "OCC":
            retention["captures"] = trace_batches(engine, encoded, tokenizer.pad_token_id)
        engine.close()
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        after = torch.cuda.memory_allocated()
        if label == "OCC":
            retention["after"] = snapshot()
            retention["disabled"] = enable_trace(False)
            atomic_json(out / "probe-allocator.json", retention)
        with (out / ("probe-" + label + ".jsonl")).open("x", encoding="utf-8") as file:
            for r in results:
                file.write(json.dumps(r, allow_nan=False) + "\n")
        summary = summarize_pairs(results, cfg["worlds"])
        for f, values in summary.items():
            emit("probe/" + label + "/" + f, step=step, **values["mean"])
        records[label] = dict(
            intervention=intervention,
            stats=summary,
            peak_bytes=peak,
            live_before=before,
            live_after=after,
            argmax_letter_rate=statistics.mean(r["argmax_is_letter"] for r in results),
        )
        atomic_json(out / "probe-partial.json", records)
        emit(
            "probe_progress",
            step=step,
            model=label,
            elapsed=time.monotonic() - started,
            examples=len(rows),
            peak_gib=peak / 2**30,
            after_release_gib=after / 2**30,
            letter_rate=records[label]["argmax_letter_rate"],
        )
    diff = {
        k: paired_worlds(records["OCC"]["stats"], row["stats"])
        for k, row in records.items()
        if k != "OCC"
    }
    atomic_json(out / "probe-results.json", {"models": records, "effects": diff})
    if cfg.get("time_decode"):
        from occ_distill.evaluation.loop_decode_probe import compare

        model_name = cfg["time_decode"]
        path = weights[model_name]
        if read(path / "channel-selection.json")["variant"] != "loop_delta":
            raise ValueError("Decode timing requires trained loop weights")
        engine = Engine(ROOT, group="Full", checkpoint=path)
        try:
            results = compare(engine, encoded, tokenizer.pad_token_id)
            atomic_json(out / "probe-decode.json", results)
            for batch, row in results.items():
                emit(
                    f"probe/decode-{batch}",
                    step=len(weights),
                    **{k: v for k, v in row.items() if isinstance(v, (float, bool))},
                    **row["projections"],
                )
        finally:
            engine.close()
            gc.collect()
            torch.cuda.empty_cache()
            retention["after_decode"] = snapshot()
            atomic_json(out / "probe-allocator.json", retention)
    emit("probe_complete", step=len(weights), models=len(weights), examples=len(rows))


if __name__ == "__main__":
    tracking.start("paired-reasoning")
    try:
        main()
    finally:
        tracking.finish()
