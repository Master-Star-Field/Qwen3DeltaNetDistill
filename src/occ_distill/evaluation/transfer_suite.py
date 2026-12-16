"""Repeat all seven non-agent tasks for a predeclared sequence of checkpoints.

The inputs, scorer and unmodified teacher are common to every contrast.
The initialization-only control is constructed in RAM from OCC, never loaded
from the distilled tensors. No benchmark scores are used to choose a model.
"""

import gc
import re
import argparse
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.paths import ROOT
from occ_distill.runtime.events import emit
from occ_distill.data.holdout_guard import verify_inputs, verify_benchmark
from occ_distill.evaluation.protocol import SUITE_RESULTS, suite_complete
from occ_distill.evaluation.loop_controls import validate_controls, apply_intervention
from occ_distill.evaluation.transfer_exam import VARIANTS
from occ_distill.evaluation.paired_reasoning import read, identities

STABILITY = ["OCC", "Four", "Init", "Loop", "Repeat"]
PLACEMENT = {"Four": [3, 4, 6, 7], "Init": list(range(8)), "Loop": list(range(8))}


def study_identities(cfg, series):
    """The repeated original and two student geometries share one evaluator."""
    if "acceleration" in cfg:
        from occ_distill.evaluation.shared_accel import paths

        return paths(cfg, series)
    if "attribution" in cfg:
        from occ_distill.evaluation.attribution import paths

        return paths(cfg, series)
    if "runtime" in cfg:
        from occ_distill.evaluation.runtime_trial import paths

        return paths(cfg, series)
    if list(cfg["models"]) != STABILITY:
        return identities(cfg, series)
    validate(cfg)
    weights = {"OCC": None}
    for name in ("Four", "Loop"):
        one = dict(
            cfg, models={"OCC": None, name: cfg["models"][name]}, active_groups=PLACEMENT[name]
        )
        weights[name] = identities(one, series)[name]
    return {
        "OCC": None,
        "Four": weights["Four"],
        "Init": weights["Loop"],
        "Loop": weights["Loop"],
        "Repeat": None,
    }


def stability_check(cfg):
    names = list(cfg["models"])
    if names != STABILITY:
        if "placement" in cfg:
            raise ValueError("Unexpected placement override")
        return
    if (
        cfg.get("placement") != PLACEMENT
        or cfg["models"]["Repeat"] is not None
        or cfg["active_groups"] != list(range(8))
    ):
        raise ValueError("Unpinned baseline repeat or group coverage")
    for label, parent in [("Four", 5), ("Loop", 26)]:
        item = cfg["models"][label]
        if item["folder"] != f"annekov_sid_noise_test_{parent}/checkpoints/candidate-256":
            raise ValueError("Changed source of matched coverage study")


def validate(cfg):
    if len({"acceleration", "attribution", "runtime"} & cfg.keys()) > 1:
        raise ValueError("Conflicting inference study designs")
    if "acceleration" in cfg:
        from occ_distill.evaluation.shared_accel import validate as validate_accel

        return validate_accel(cfg)
    if "attribution" in cfg:
        from occ_distill.evaluation.attribution import validate as validate_attribution

        return validate_attribution(cfg)
    if "runtime" in cfg:
        from occ_distill.evaluation.runtime_trial import validate as validate_runtime

        return validate_runtime(cfg)
    if "frozen" in cfg:
        raise ValueError("Missing runtime design")
    stability_check(cfg)
    names = list(cfg["models"])
    prefix = names == ["OCC", "Loop", "KV8"]
    if prefix != ("prefix_study" in cfg):
        raise ValueError("Missing or unexpected cache design")
    if prefix:
        from occ_distill.evaluation.prefix_probe import validate as validate_cache

        validate_cache(cfg)
    shared = cfg.get("compression") == {"Packed": "shared_866"}
    compiled = cfg.get("compression") == {"Packed": "compiled_int8"} or shared
    if shared and "vocabulary" not in cfg:
        from occ_distill.evaluation.shared_export import validate_shared

        validate_shared(cfg)
    if "vocabulary" in cfg:
        from occ_distill.evaluation.vocab_export import validate_vocab

        validate_vocab(cfg)
    lowbits = cfg.get("compression") == {"Packed": "joint_lowbits"}
    if (lowbits or shared) != ("calibration" in cfg):
        raise ValueError("Missing or unexpected calibration design")
    if lowbits:
        from occ_distill.evaluation.lowbit_calibration import SPEC

        if (
            cfg["calibration"] != SPEC
            or cfg["manifest_sha256"] != SPEC["manifest"]
            or SPEC["manifest"] not in cfg["inputs"].values()
        ):
            raise ValueError("Unknown calibration population")
    partition = cfg.get("compression") == {"Packed": "partitioned_bf16"}
    if partition != ("decode_plan" in cfg):
        raise ValueError("Missing or unexpected fixed projection plan")
    if partition:
        from occ_distill.evaluation.fixed_partition import validate_plan

        validate_plan(cfg["decode_plan"])
    if (
        names
        not in [
            VARIANTS,
            STABILITY,
            ["OCC", "Loop", "KV8"],
            ["OCC", "Init", "Loop", "RLL"],
            ["OCC", "W454", "RLW", "Warm", "Post"],
            ["OCC", "Loop", "Packed"],
            ["OCC", "Loop", "Packed", "RLP"],
        ]
        or (
            cfg["active_groups"] != [3, 4, 6, 7]
            and not (
                (compiled or partition or lowbits or prefix or names == STABILITY)
                and cfg["active_groups"] == list(range(8))
            )
        )
        or cfg["seed"] != 2926
        or cfg["models"]["OCC"] is not None
    ):
        raise ValueError("Unexpected paired series")
    controls = validate_controls(cfg)
    if controls != ({"Init": "initialize"} if "Init" in names else {}):
        raise ValueError("Wrong initialization control")
    if ("exam" in cfg) != (names == VARIANTS):
        raise ValueError("Unpinned transfer exam")
    if names == VARIANTS:
        from occ_distill.data.transfer_exam import make_exam, verify_exam
        from occ_distill.evaluation.transfer_exam import BATCH, LIMITS

        exam = cfg["exam"]
        design = verify_exam(make_exam())
        if (
            any(exam.get(k) != v for k, v in design.items())
            or exam.get("batch") != BATCH
            or exam.get("limits") != list(LIMITS)
            or not re.fullmatch(r"[a-f0-9]{64}", exam.get("input_sha256", ""))
            or type(exam.get("tokens")) is not int
            or exam["tokens"] <= 0
        ):
            raise ValueError("Incorrect exam lock")
    if "Packed" in names:
        if (
            cfg["models"]["Packed"] != cfg["models"]["Loop"]
            or (
                not (compiled or partition or lowbits)
                and cfg.get("compression") != {"Packed": "int8_shared"}
            )
            or ((compiled or partition or lowbits) and names != ["OCC", "Loop", "Packed"])
        ):
            raise ValueError("Unpinned core intervention")
    elif "compression" in cfg:
        raise ValueError("Unexpected core intervention")
    if len(cfg["inputs"]) != 2:
        raise ValueError("Need both sealed datasets")
    for key, value in cfg["inputs"].items():
        if not re.fullmatch(r"[a-f0-9]{64}", value) or key != "loop-guarded-" + value[:12]:
            raise ValueError("Incorrect corpus identity")
    ids = set()
    for name in names[1:]:
        if name == "Repeat":
            continue
        item = cfg["models"][name]
        h = item["training.pt"]
        if not re.fullmatch(
            r"annekov_sid_noise_test_\d+/checkpoints/(?:global-candidate-454|candidate-(?:64|128|256|512|2048|4096|6144|8202)|warmup|grpo)",
            item["folder"],
        ):
            raise ValueError("Unexpected model location")
        if not all(
            re.fullmatch(r"[a-f0-9]{64}", item[k])
            for k in ("training.pt", "channel-selection.json")
        ):
            raise ValueError("Missing checkpoint identity")
        if name not in controls and name not in ("Packed", "KV8"):
            if h in ids:
                raise ValueError("Duplicate trained model")
            ids.add(h)
    return controls


def export_model(model, cfg, previous=None):
    if "vocabulary" in cfg:
        raise ValueError("Both vocabulary arms need a named export")
    if cfg["compression"] == {"Packed": "compiled_int8"}:
        from occ_distill.evaluation.compiled_intervention import compile_export

        report = compile_export(
            model,
            active=cfg["active_groups"],
            layout=None if previous is None else previous["layout"],
        )
    elif cfg["compression"] == {"Packed": "shared_866"}:
        from occ_distill.evaluation.shared_export import export_shared

        report = export_shared(model, cfg, details=previous is None)
    elif cfg["compression"] == {"Packed": "joint_lowbits"}:
        from occ_distill.evaluation.lowbit_intervention import export_residues

        report = export_residues(
            model, cfg=cfg, layout=None if previous is None else previous["layout"]
        )
    elif cfg["compression"] == {"Packed": "int8_shared"}:
        from occ_distill.evaluation.core_intervention import repack

        report = repack(model, details=previous is None)
    elif cfg["compression"] == {"Packed": "partitioned_bf16"}:
        from occ_distill.evaluation.fixed_partition import install

        report = install(model, cfg["active_groups"], cfg["decode_plan"])
    else:
        raise ValueError("Unknown compression profile")
    if previous is not None and (
        report.keys() != previous.keys()
        or any(report[k] != previous[k] for k in report if k not in ("rows", "screen"))
    ):
        raise ValueError("Export mismatch across processes")
    return report


def verify_lineage(cfg, folders):
    checks = (
        [("Loop", "RLL")]
        if "Loop" in folders
        else [("W454", "RLW"), ("W454", "Warm"), ("Warm", "Post")]
    )
    if list(folders) == VARIANTS:
        checks = [("Loop", name) for name in VARIANTS[2:]]
    if "KV8" in folders:
        checks = []
        if folders["Loop"] != folders["KV8"]:
            raise ValueError("Cache study requires identical weights")
    if "Packed" in folders:
        checks = [("Loop", "RLP")] if "RLP" in folders else []
        if folders["Loop"] != folders["Packed"]:
            raise ValueError("Different parents for the core comparison")
    if list(folders) == STABILITY:
        checks = []
        if (
            folders["OCC"] is not None
            or folders["Repeat"] is not None
            or folders["Loop"] != folders["Init"]
        ):
            raise ValueError("Invalid repeated original or initial parent")
    for parent, next_ in checks:
        info = read(folders[next_] / "manifest.json")
        if (
            info["parent_sha256"] != cfg["models"][parent]["training.pt"]
            or info["training_sha256"] != cfg["models"][next_]["training.pt"]
            or info["step"] != (240 if next_ == "Warm" else 64)
            or not 0 < info["updates"] <= info["step"]
            or not sum(info["changed_bfloat16"].values())
        ):
            raise ValueError("Invalid parent, budget or untouched checkpoint")
    for name, folder in folders.items():
        if "attribution" in cfg and name in ("Direct", "Common"):
            if folder is not None:
                raise ValueError("Ordinary quantization cannot load student weights")
            continue
        if name in ("OCC", "Repeat", "Tuned"):
            continue
        model = read(folder / "channel-selection.json")
        active = cfg.get("placement", {}).get(name, cfg["active_groups"])
        if (list(folders) == STABILITY or "KV8" in folders or "Packed" in folders) and model[
            "active_groups"
        ] != active:
            raise ValueError("Coverage metadata changed")
        if model["variant"] != ("loop_delta" if "Loop" in folders else "wrr"):
            raise ValueError("Architecture changed")
        if "Loop" in folders and any(model["schedules"].get(str(g)) != [0, 1, 2] for g in active):
            raise ValueError("Changed depth")


def protected_inputs(cfg, model):
    holdout = None
    for name, expected in cfg["inputs"].items():
        folder = ROOT.parent / name
        if folder.resolve() != folder or any(
            (folder / f).is_symlink() for f in ("manifest.json", "train.jsonl", "validation.jsonl")
        ):
            raise ValueError("Invalid corpus path")
        manifest = verify_inputs(
            folder, ROOT / "data/evaluation", model / "tokenizer.json", expected
        )
        if holdout is not None and holdout != manifest["holdout"]:
            raise ValueError("Varying exclusion sets")
        holdout = manifest["holdout"]
    return holdout


def run(cfg):
    from transformers import AutoTokenizer

    from occ_distill.evaluation.tiny import run_tiny
    from occ_distill.evaluation.ruler import run_ruler
    from occ_distill.evaluation.common import OUTPUT, progress
    from occ_distill.evaluation.engine import Engine
    from occ_distill.runtime.provenance import record_evaluation
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files

    modes = validate(cfg)
    folders = study_identities(cfg, ROOT.parent)
    verify_lineage(cfg, folders)
    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, cfg)
    verify_evaluation_files(cfg)
    guard = protected_inputs(cfg, model)
    if "prefix_study" in cfg or cfg.get("runtime", {}).get("cache") in ("prefix", "prefix_arena"):
        from occ_distill.evaluation.prefix_verify import verify as check_decoder

        atomic_json(
            ROOT / "runs/prefix-check.json",
            check_decoder(fixed_workspace=cfg.get("runtime", {}).get("cache") == "prefix_arena"),
        )
        gc.collect()
        torch.cuda.empty_cache()
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    if any(OUTPUT.iterdir()):
        raise FileExistsError("Use a fresh evaluation directory")
    record_evaluation(None, ["OCC"])
    provenance = read(OUTPUT / "provenance.json")
    provenance["identity"].update(
        contrasts=cfg["models"], interventions=modes, guards=cfg["inputs"]
    )
    if "runtime" in cfg:
        provenance["identity"].update(frozen=cfg["frozen"], runtime=cfg["runtime"])
    if "acceleration" in cfg:
        provenance["identity"].update(
            frozen=cfg["frozen"], acceleration=cfg["acceleration"], decode_plan=cfg["decode_plan"]
        )
    if "attribution" in cfg:
        provenance["identity"].update(frozen=cfg["frozen"], attribution=cfg["attribution"])
    if cfg.get("placement"):
        provenance["identity"]["placement"] = cfg["placement"]
    if cfg.get("prefix_study"):
        provenance["identity"]["prefix_study"] = cfg["prefix_study"]
    if cfg.get("compression"):
        provenance["identity"]["compression"] = cfg["compression"]
    if cfg.get("vocabulary"):
        provenance["identity"]["vocabulary"] = cfg["vocabulary"]
    if cfg.get("exam"):
        provenance["identity"]["exam"] = cfg["exam"]
    atomic_json(OUTPUT / "provenance.json", provenance)
    results = {}
    for step, (label, folder) in enumerate(folders.items(), 1):
        progress(f"Running fixed non-agent comparison {label}", model=label)
        intervention = None
        exam = None
        for suite, runner in [("tiny", run_tiny), ("ruler", run_ruler)]:
            torch.manual_seed(cfg["seed"])
            if "attribution" in cfg:
                from occ_distill.evaluation import attribution

                engine = attribution.engine(cfg, label, ROOT, folder)
            elif "runtime" in cfg:
                from occ_distill.evaluation import runtime_trial

                engine = runtime_trial.engine(cfg, label, ROOT, folder)
            elif label in ("OCC", "Repeat") or label in modes:
                engine = Engine(ROOT)
            elif label == "KV8":
                from occ_distill.evaluation.prefix_engine import PrefixEngine

                engine = PrefixEngine(ROOT, checkpoint=folder, backend="fused")
            elif label == "Loop" and "KV8" in folders:
                engine = Engine(
                    ROOT,
                    group="Full",
                    checkpoint=folder,
                    cache_quantum=128,
                    prefill_layout="grouped",
                )
            else:
                engine = Engine(ROOT, group="Full", checkpoint=folder)
            try:
                if label in modes:
                    intervention = apply_intervention(
                        engine.model, read(folder / "channel-selection.json"), modes[label]
                    )
                    gc.collect()
                    torch.cuda.empty_cache()
                if "acceleration" in cfg:
                    from occ_distill.evaluation import shared_accel

                    intervention = shared_accel.apply(engine.model, cfg, label, intervention)
                    gc.collect()
                    torch.cuda.empty_cache()
                elif "attribution" in cfg:
                    intervention = attribution.apply(engine.model, cfg, label, intervention)
                    gc.collect()
                    torch.cuda.empty_cache()
                elif "runtime" in cfg:
                    intervention = runtime_trial.apply(engine.model, cfg, label, intervention)
                    gc.collect()
                    torch.cuda.empty_cache()
                elif label in ("Loop", "Packed") and "vocabulary" in cfg:
                    from occ_distill.evaluation.vocab_export import export_vocab

                    report = export_vocab(engine.model, cfg, label, intervention)
                    if suite == "tiny":
                        intervention = report
                    gc.collect()
                    torch.cuda.empty_cache()
                elif label == "Packed":
                    report = export_model(engine.model, cfg, intervention)
                    if suite == "tiny":
                        intervention = report
                    gc.collect()
                    torch.cuda.empty_cache()
                if "exam" in cfg and suite == "tiny":
                    from occ_distill.evaluation.transfer_exam import run as exam_run

                    exam = exam_run(engine, tokenizer, label, cfg)
                    torch.manual_seed(cfg["seed"])
                    gc.collect()
                    torch.cuda.empty_cache()
                if "runtime" in cfg or "acceleration" in cfg:
                    from occ_distill.evaluation import runtime_trial as replay

                    replay.record_generation(engine, runner, tokenizer, label, suite)
                else:
                    runner(engine, tokenizer, label)
                if not suite_complete(OUTPUT, label, suite):
                    raise RuntimeError("Incomplete benchmark suite")
            finally:
                engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
        verify_benchmark(OUTPUT / label, guard)
        if any(
            len(r.get("prompt_sha256", "")) != 64
            for r in read(OUTPUT / label / "RULER.json")["records"]
        ):
            raise ValueError("Missing long prompt identity")
        scores = {
            task: read(OUTPUT / label / f"{task}.json")["score"]
            for key in ("tiny", "ruler")
            for task in SUITE_RESULTS[key]
        }
        results[label] = dict(scores=scores, intervention=intervention)
        extra = {}
        if exam is not None:
            results[label]["exam"] = exam
            for limit, entry in exam.items():
                extra["exam_strict_" + limit] = entry["exact"] / cfg["exam"]["prompts"]
                extra["exam_joint_" + limit] = entry["joint"] / cfg["exam"]["worlds"]
                extra["exam_cut_" + limit] = entry["cut"] / cfg["exam"]["prompts"]
        emit("probe_progress", step=step, model=label, **scores, **extra)
    verify_evaluation_files(cfg)
    if folders != study_identities(cfg, ROOT.parent):
        raise RuntimeError("Checkpoint changed during the comparison")
    progress("Completed paired non-agent evaluation", complete=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    cfg = read(parser.parse_args().profile)
    tracking.start("paired-transfer")
    try:
        results = run(cfg)
        atomic_json(ROOT / "runs/probe-results.json", {"models": results})
        if "compression" not in cfg and "prefix_study" not in cfg:
            emit(
                "probe_complete",
                step=len(results),
                models=len(results),
                examples=720 * len(results),
            )
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
