"""Evaluate nested answer budgets after packing. No rewards or target-aware stops."""

import gc
import argparse
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.evaluation import answer_budget as budget
from occ_distill.evaluation import frozen_student
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.evaluation.loop_controls import apply_intervention
from occ_distill.evaluation.paired_reasoning import read, identities

MODELS = ("OCC", "Init", "Loop", "Vocab", "Shared")
SOURCE = "annekov_sid_noise_test_5/runs/evaluation/OCC/tinyGSM8k.json"
FILE = "b479a5578d61f5a43defd82778d483280efe0e6bc1d82f306bc266273b324d62"
PLAN = "afa90fcb1e8653cc0940522ee2aff306171d35a71ce3e3459e2c2fe65b9e40de"


def validate(cfg):
    if (
        cfg["question_source"] != SOURCE
        or cfg["question_sha256"] != FILE
        or cfg["design_sha256"] != PLAN
        or cfg["batch"] != budget.BLOCK
        or cfg["limits"] != list(budget.LIMITS)
        or cfg["controls"] != {"Init": "initialize"}
        or list(cfg["models"]) != ["OCC", "Loop"]
        or tuple(cfg["delivery"]) != MODELS
        or any(cfg["delivery"][key] is not None for key in MODELS[:3])
        or "unseen" in cfg
    ):
        raise ValueError("Unexpected delivery design")
    for name, n in (("Vocab", 44), ("Shared", 51)):
        q = cfg["delivery"][name]
        frozen_student.validate_parent(dict(cfg, frozen=q))
        if q["origin"] != n:
            raise ValueError("Different deployment")


def preflight(cfg, series):
    validate(cfg)
    source = series / SOURCE
    frozen_student.verified(source, FILE)
    for name in MODELS[3:]:
        frozen_student.source_profile(dict(cfg, frozen=cfg["delivery"][name]), series)
    folder = identities(cfg, series)["Loop"]
    selection = read(folder / "channel-selection.json")
    if selection["schedules"] != {str(k): [0, 1, 2] for k in range(8)}:
        raise ValueError("Incomplete depth visits")
    return source, folder, selection


def prompt_plan(source, encode):
    rows = budget.prompts(read(source), encode)
    if budget.digest(rows) != PLAN:
        raise ValueError("Changed prompt plan")
    return rows


def summary(rows):
    if len(rows) != 100 or [r["id"] for r in rows] != list(range(100)):
        raise ValueError("Incomplete greedy panel")
    return {
        f"parsed_{cap}": sum(r["prefixes"][str(cap)]["answer"] is not None for r in rows)
        for cap in budget.LIMITS
    }


def run(cfg):
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files

    src, folder, selection = preflight(cfg, ROOT.parent)
    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, cfg)
    verify_evaluation_files(cfg)
    if sha256(model / "tokenizer.json") != cfg["tokenizer_sha256"]:
        raise ValueError("Different tokenizer")
    tk = AutoTokenizer.from_pretrained(model, local_files_only=True)
    plan = prompt_plan(src, lambda s: tk.encode(s, add_special_tokens=False))
    torch.set_num_threads(8)
    env = dict(
        gpu=torch.cuda.get_device_name(),
        pytorch=str(torch.__version__),
        eos=tk.eos_token_id,
        pad=tk.pad_token_id,
    )
    results = {}
    for step, label in enumerate(MODELS, 1):
        torch.manual_seed(cfg["seed"])
        engine = (
            Engine(ROOT)
            if label in ("OCC", "Init")
            else Engine(ROOT, group="Full", checkpoint=folder)
        )
        try:
            if (
                engine.cache_quantum != 2048
                or engine.prefill_tokens != 256
                or engine.prefill_layout != "standard"
            ):
                raise ValueError("Changed cache design")
            if label == "Init":
                apply_intervention(engine.model, selection, "initialize")
            if label in MODELS[3:]:
                frozen_student.replay(engine.model, dict(cfg, frozen=cfg["delivery"][label]))
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            records = budget.generate(engine, tk, plan)
            totals = summary(records)
            target = ROOT / "runs" / f"lengths-{label}.json"
            atomic_json(
                target,
                dict(
                    model=label,
                    environment=dict(env, prefill=engine.prefill_tokens),
                    records=records,
                ),
            )
            results[label] = dict(**totals, sha256=sha256(target), examples=len(records))
            emit(
                "probe_progress",
                step=step,
                model=label,
                examples=len(records),
                **totals,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
        finally:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
    atomic_json(
        ROOT / "runs/probe-results.json",
        dict(models=results, gpu=env["gpu"], delivery=cfg["delivery"]),
    )
    emit("probe_complete", step=len(MODELS), examples=len(MODELS) * 100, models=len(MODELS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    tracking.start("delivery-probe")
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
