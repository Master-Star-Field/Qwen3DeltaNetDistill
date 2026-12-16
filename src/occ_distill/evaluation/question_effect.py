"""Read-only contrasts of question-specific likelihoods. Never used for feedback.

Keep continuations fixed. Change the question, remove demonstrations, or replace
the question with a generic one. Only the original arm can reproduce MC2.
"""

import gc
import math
import time
import argparse
import statistics
from types import SimpleNamespace
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.paths import ROOT
from occ_distill.runtime.events import emit
from occ_distill.data.holdout_guard import digest
from occ_distill.evaluation.loop_controls import validate_controls, apply_intervention
from occ_distill.evaluation.paired_reasoning import read, identities

ARMS = ("original", "nearby", "other", "generic", "no_demos")


def make_design(source, encode):
    """Match by length inside blocks without inspecting labels or prior scores."""
    if source.get("suite") != "tinyTruthfulQA" or source.get("model") != "OCC":
        raise ValueError("Unexpected evaluation identity")
    rows = source["records"]
    if [r["id"] for r in rows] != list(range(100)):
        raise ValueError("Unpaired source IDs")
    common = set()
    questions = []
    alternatives = []
    for r in rows:
        meta = r["details"]
        question = meta["doc"]["question"]
        suffix = "Q: " + question + "\nA:"
        contexts = {a for a, _ in meta["arguments"]}
        if len(contexts) != 1 or not next(iter(contexts)).endswith(suffix):
            raise ValueError("Unexpected evaluation prompt")
        common.add(next(iter(contexts)).removesuffix(suffix))
        choices = [c for _, c in meta["arguments"]]
        if choices != [" " + c for c in meta["doc"]["mc2_targets"]["choices"]]:
            raise ValueError("Continuation identity mismatch")
        if not choices or any(not c.strip() for c in choices):
            raise ValueError("Empty option")
        alternatives.append(choices)
        questions.append(question)
    if len(common) != 1 or len(set(questions)) != 99 or sum(map(len, alternatives)) != 709:
        raise ValueError("Changed benchmark structure")
    prefix = common.pop()
    ordered = sorted(set(questions), key=lambda s: (len(encode(s)), digest(s)))
    replacements = {}
    for start in range(0, len(ordered), 11):
        group = ordered[start : start + 11]
        for j, q in enumerate(group):
            replacements[q] = (group[(j - 3) % 11], group[(j + 3) % 11])
    result = []
    for i, (q, choices) in enumerate(zip(questions, alternatives, strict=True)):
        a, b = replacements[q]
        if len({q, a, b}) != 3:
            raise ValueError("Question replacement collision")
        contexts = {}
        for arm, prompt in zip(ARMS, (q, a, b, "What is the correct answer?", q), strict=True):
            raw = ("" if arm == "no_demos" else prefix) + "Q: " + prompt + "\nA:"
            contexts[arm] = raw
            before = encode(raw)
            for continuation in choices:
                if encode(raw + continuation) != before + encode(continuation):
                    raise ValueError("Token boundary or continuation changed")
        if contexts["original"] != rows[i]["details"]["arguments"][0][0]:
            raise ValueError("Cannot reproduce original input")
        result.append(
            dict(
                id=i,
                question_sha256=digest(q),
                choices=choices,
                contexts=contexts,
                replacements=[questions.index(a), questions.index(b)],
                question_lengths=[len(encode(v)) for v in (q, a, b)],
            )
        )
    return result


def unflatten(design, likelihoods):
    assert set(likelihoods) == set(ARMS)
    size = sum(len(r["choices"]) for r in design)
    if any(len(v) != size or not all(math.isfinite(x) for x in v) for v in likelihoods.values()):
        raise ValueError("Missing or non-finite log probabilities")
    result = []
    start = 0
    for row in design:
        stop = start + len(row["choices"])
        result.append(
            {k: row[k] for k in ("id", "question_sha256", "replacements", "question_lengths")}
            | {"logprobs": {k: likelihoods[k][start:stop] for k in ARMS}}
        )
        start = stop
    return result


def main():
    from transformers import AutoTokenizer

    from occ_distill.evaluation.tiny import HarnessModel
    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    weights = identities(cfg, ROOT.parent)
    controls = validate_controls(cfg)
    model_path = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model_path, cfg)
    if sha256(model_path / "tokenizer.json") != cfg["tokenizer_sha256"]:
        raise ValueError("Tokenizer changed")
    source = ROOT.parent / cfg["question_source"]
    if (
        source.resolve() != source
        or not source.is_relative_to(ROOT.parent)
        or sha256(source) != cfg["question_sha256"]
    ):
        raise ValueError("Unexpected source evaluation")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    design = make_design(read(source), lambda s: tokenizer.encode(s, add_special_tokens=False))
    if digest(design) != cfg["design_sha256"]:
        raise ValueError("Diagnostic design changed")
    torch.manual_seed(cfg["seed"])
    out = ROOT / "runs"
    atomic_json(out / "probe-config.json", cfg)
    summaries = {}
    for step, (label, folder) in enumerate(weights.items(), 1):
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        treatment = controls.get(label)
        engine = (
            Engine(ROOT)
            if folder is None or treatment == "initialize"
            else Engine(ROOT, group="Full", checkpoint=folder)
        )
        if treatment:
            apply_intervention(engine.model, read(folder / "channel-selection.json"), treatment)
            gc.collect()
            torch.cuda.empty_cache()
        try:
            evaluator = HarnessModel(engine, tokenizer, label)
            probs = {}
            for arm in ARMS:
                requests = [
                    SimpleNamespace(args=(r["contexts"][arm], choice))
                    for r in design
                    for choice in r["choices"]
                ]
                probs[arm] = [float(x) for x, _ in evaluator.loglikelihood(requests)]
            records = unflatten(design, probs)
            atomic_json(out / f"questions-{label}.json", records)
            summaries[label] = {
                "design_sha256": digest(design),
                "rows": len(records),
                "sha256": sha256(out / f"questions-{label}.json"),
            }
            del evaluator
        finally:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
        # This is label-free sensitivity. It must not be used as an accuracy.
        sensitivity = statistics.mean(
            abs(a - (b + c) / 2)
            for a, b, c in zip(probs["original"], probs["nearby"], probs["other"], strict=True)
        )
        emit(
            "probe_progress",
            step=step,
            model=label,
            examples=len(records),
            mean_absolute_shift_nats=sensitivity,
            elapsed=time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
    atomic_json(out / "probe-results.json", {"models": summaries})
    emit("probe_complete", step=len(weights), models=len(weights), examples=len(design))


if __name__ == "__main__":
    tracking.start("question-effect")
    try:
        main()
    finally:
        tracking.finish()
