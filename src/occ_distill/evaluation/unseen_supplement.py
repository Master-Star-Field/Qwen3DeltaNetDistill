"""Descriptive post-selection transfer check on a distinct, frozen question list."""

import gc
import argparse
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.evaluation import unseen_probe, frozen_student
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.data.unseen_pairs import COUNT, SUITES
from occ_distill.evaluation.paired_reasoning import read, identities

TARGET = {
    "arm": "C",
    "source_sha256": "f6f6ed7d46e1ee7ead764179a526d734f1c5123eb2c3157cf847713870fe77f3",
    "tokens": 61992,
    "layout_sha256": "f8045a773b3f9636824579adbceafa5237010056c7789f9239808e43691dd023",
    "labels": [32, 33, 34, 35, 36],
    "views": 512,
    "unique": 256,
    "file_sha256": "fd3f33d44cacce4977af66cda793148705eeea254a898eed48499c6bab5b601d",
    "sources": {
        "BoolQ": "52355d11524b4b874a9b9dcc278feb10f672d52c4f4eff9872e695ede59820f8",
        "CommonsenseQA": "bdbd9bf9cc4d2349b24901038b2ab2f58e10e4e507ad2fd425dca55cd3cb6660",
    },
    "batch": 16,
}
ORIGINS = {"Prefix": 44, "Six": 58}


def validate(cfg):
    trial = cfg["supplement"]
    if (
        set(trial) != {"plan", "seal", "weights", "cache"}
        or trial["cache"] != "prefix_arena"
        or not all(frozen_student.digest(trial[k]) for k in ("plan", "seal"))
        or tuple(trial["weights"]) not in (("Prefix",), ("Prefix", "Six"))
        or cfg["unseen"] != TARGET
        or list(cfg["models"]) != ["OCC", "Loop"]
        or cfg["controls"] != {}
        or any(
            k in cfg
            for k in (
                "selection",
                "frozen",
                "calibration",
                "acceleration",
                "runtime",
                "compression",
                "decode_plan",
                "placement",
                "vocabulary",
                "exam",
            )
        )
    ):
        raise ValueError("Invalid secondary panel")
    for label, pin in trial["weights"].items():
        frozen_student.validate_parent(dict(cfg, frozen=pin))
        if pin["origin"] != ORIGINS[label]:
            raise ValueError("Incorrect comparison weights")
        if label == "Six" and pin["receipt"]["parent"] != trial["weights"]["Prefix"]["receipt"]:
            raise ValueError("Different recurrent or vocabulary weights")
    return ("OCC", *trial["weights"])


def preflight(cfg, series):
    validate(cfg)
    for pin in cfg["supplement"]["weights"].values():
        frozen_student.source_profile(dict(cfg, frozen=pin), series)
    folder = identities(cfg, series)["Loop"]
    selection = read(folder / "channel-selection.json")
    if selection["schedules"] != {str(k): [0, 1, 2] for k in range(8)}:
        raise ValueError("Incomplete depth visits")
    return folder


def exposure(rows, chunk=256):
    """Count real prompt tokens read back from quantized storage by the next tile."""
    if len(rows) != COUNT * 2 or chunk != 256:
        raise ValueError("Unregistered prompt layout")
    seen = chunks = examples = readback = 0
    for view in range(2):
        subset = rows[view::2]
        for j in range(0, len(subset), 16):
            block = subset[j : j + 16]
            if any(r["view"] != view or not 1 <= len(r["ids"]) <= 512 for r in block):
                raise ValueError("Invalid question order or length")
            lengths = [len(r["ids"]) for r in block]
            width = max(lengths)
            if width > chunk:
                chunks += 1
                seen += len(block)
                valid = [max(n - (width - chunk), 0) for n in lengths]
                examples += sum(v > 0 for v in valid)
                readback += sum(valid)
    return dict(blocks=chunks, requests=seen, valid_requests=examples, valid_tokens=readback)


def run(cfg):
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files
    from occ_distill.evaluation.prefix_engine import PrefixEngine

    names = validate(cfg)
    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, cfg)
    verify_evaluation_files(cfg)
    folder = preflight(cfg, ROOT.parent)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    tk = AutoTokenizer.from_pretrained(model, local_files_only=True)
    records = unseen_probe.inputs(cfg, ROOT.parent, model, tk)
    labels = cfg["unseen"]["labels"]
    reports = {}
    step = 0
    for name in names:
        torch.manual_seed(cfg["seed"])
        engine = (
            Engine(ROOT)
            if name == "OCC"
            else PrefixEngine(ROOT, checkpoint=folder, backend="fused", fixed_workspace=True)
        )
        try:
            if engine.prefill_tokens != 256:
                raise ValueError("Unverified chunk size")
            treatment = None
            if name != "OCC":
                pin = cfg["supplement"]["weights"][name]
                treatment = frozen_student.replay(engine.model, dict(cfg, frozen=pin))
            gc.collect()
            torch.cuda.empty_cache()
            scores = {}
            history = {}
            for suite in SUITES:
                rows = [r for r in records if r["dataset"] == suite]
                history[suite] = exposure(rows) if name != "OCC" else None
                item = unseen_probe.suite_scores(
                    engine, rows, labels, tk.pad_token_id, cfg["unseen"]["batch"]
                )
                scores[suite] = item["scores"]
                atomic_json(
                    ROOT / f"runs/unseen-{name}-{suite}.json", dict(model=name, suite=suite, **item)
                )
                step += 1
                emit(
                    "probe_progress",
                    step=step,
                    model=name,
                    suite=suite,
                    examples=len(rows),
                    **item["scores"],
                )
            reports[name] = dict(intervention=treatment, scores=scores, history=history)
        finally:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
    atomic_json(
        ROOT / "runs/probe-results.json",
        dict(models=reports, design=cfg["unseen"], gpu=torch.cuda.get_device_name()),
    )
    emit("probe_complete", step=step, examples=step * COUNT * 2, models=len(reports))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    validate(cfg)
    tracking.start("unseen-supplement")
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
