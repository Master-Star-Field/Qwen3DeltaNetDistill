"""Controlled, read-only interventions on the frozen loop checkpoint."""

import gc
import json
import hashlib
import argparse
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.evaluation import batch_delivery, package_transfer
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.models.deployment import tensors
from occ_distill.data.holdout_guard import verify_benchmark
from occ_distill.evaluation.protocol import SUITE_RESULTS, suite_complete
from occ_distill.evaluation.depth_route import PLANS as DEPTH_PLANS
from occ_distill.evaluation.loader_probe import memory, tensor_hash
from occ_distill.evaluation.paired_reasoning import read

PACKAGE = "a1c3c742e62088871dc50784eef528f2fdcc207d67f8a4124302a692a7eea7d5"
WEIGHTS = "5b0b309004eda2b0ea023ffeb1479cbf84cd8e38baefaf697c79453affad8622"
SCENARIOS = ((1, 512), (1, 4096), (1, 16384), (8, 4096))
PLANS = {
    **DEPTH_PLANS,
    "off": dict(method="off", groups=list(range(8)), arms=["OCC", "Loop", "Packed"], graph=True),
}


def validate(cfg):
    rest = {k: v for k, v in cfg.items() if k != "trial"}
    plan = cfg["trial"]
    package_transfer.validate(rest)
    if (
        cfg["deployment"] != PACKAGE
        or cfg["selection"] != dict(candidate=57, cache="batched", sha256=batch_delivery.PIN)
        or cfg["frozen"]["origin"] != 44
        or cfg["seed"] != 2926
        or plan.get("method") not in PLANS
        or json.dumps(plan, sort_keys=True) != json.dumps(PLANS[plan["method"]], sort_keys=True)
    ):
        raise ValueError("Unexpected frozen comparison")
    return rest


@torch.no_grad()
def inputs(model, *, disable):
    values = tensors(model)
    coeff = {k: v for k, v in values.items() if k.endswith(".input_mix")}
    if set(coeff) != {f"layers.{g * 2}.input_mix" for g in range(8)} or any(
        v.shape != (2,) or not v.is_floating_point() or not torch.isfinite(v).all()
        for v in coeff.values()
    ):
        raise ValueError("Need eight loop cells with two finite mixing values each")

    def fingerprint():
        return tensor_hash((k, v) for k, v in tensors(model).items() if k not in coeff)

    source = {k: v.float().cpu().tolist() for k, v in coeff.items()}
    if all(not any(v) for v in source.values()):
        raise ValueError("Missing learned return path")
    signature = fingerprint()
    if disable:
        for v in coeff.values():
            v.zero_()
        if fingerprint() != signature or any(torch.count_nonzero(v) for v in coeff.values()):
            raise RuntimeError("Unexpected intervention")
    return dict(
        original=source,
        disabled=disable,
        other_sha256=signature,
        effective={k: v.tanh().float().cpu().tolist() for k, v in coeff.items()},
    )


def isolated(engine):
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()


def load(label, folder, rest, tk, plan, routing):
    role = "OCC" if label == "OCC" else "Packed"
    engine, digest = batch_delivery.load_engine(role, folder, rest, tk)
    batch_delivery.check_modules(engine, role)
    size = memory(engine.model)
    if size != (8411502848 if role == "OCC" else rest["frozen"]["receipt"]["after"]) or digest != (
        None if role == "OCC" else WEIGHTS
    ):
        raise ValueError("Different deployment bytes")
    receipt = dict(weights=size, source_sha256=digest)
    stats = None
    if role == "Packed":
        receipt["mix"] = inputs(engine.model, disable=label == "Packed" and plan["method"] == "off")
    if not plan["graph"]:
        from occ_distill.evaluation.depth_route import configure

        stats = configure(engine, plan, routing, active=label == "Packed")
    return engine, receipt, stats


def timed(engine, tk, batch, length, pool):
    from occ_distill.evaluation.latency import measure

    prompts = [pool[i * 1000 : i * 1000 + length] for i in range(batch)]
    if any(len(p) != length for p in prompts):
        raise ValueError("Short timing input")
    result = measure(engine, prompts, tk, 128, 3)
    if not result["finite_final_logits"]:
        raise RuntimeError("Nonfinite score")
    return dict(
        batch=batch,
        length=length,
        prompt_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        **result,
    )


@torch.inference_mode()
def run(cfg):
    from transformers import AutoTokenizer

    from occ_distill.evaluation.tiny import run_tiny
    from occ_distill.evaluation.ruler import run_ruler
    from occ_distill.evaluation.common import OUTPUT, progress
    from occ_distill.runtime.provenance import record_evaluation
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files
    from occ_distill.evaluation.runtime_trial import record_generation
    from occ_distill.evaluation.transfer_suite import protected_inputs

    rest = validate(cfg)
    plan = cfg["trial"]
    folder = package_transfer.pending(rest, ROOT.parent)
    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, rest)
    verify_evaluation_files(rest)
    guard = protected_inputs(rest, model)
    torch.set_num_threads(8)
    torch.manual_seed(cfg["seed"])
    tk = AutoTokenizer.from_pretrained(model, local_files_only=True)
    record_evaluation(None, ["OCC"])
    provenance = read(OUTPUT / "provenance.json")
    provenance["identity"].update(
        trial=plan, package=PACKAGE, guards=rest["inputs"], contrasts=plan["arms"]
    )
    atomic_json(OUTPUT / "provenance.json", provenance)
    routing = None
    if plan["method"] != "off":
        from occ_distill.evaluation.depth_route import calibrate

        engine, digest = batch_delivery.load_engine("Packed", folder, rest, tk)
        if digest != WEIGHTS:
            raise ValueError("Changed calibration checkpoint")
        try:
            routing = calibrate(
                engine, tk, plan, ROOT.parent / ("loop-guarded-" + rest["manifest_sha256"][:12])
            )
            atomic_json(ROOT / "runs/probe-routing.json", routing)
        finally:
            isolated(engine)
            del engine
    with (ROOT / "data/test.jsonl").open() as f:
        pool = [tok for row in f for tok in json.loads(row)["ids"]]
    results = {}
    step = 0
    common = None
    for label in plan["arms"]:
        arm = results[label] = dict(timing=[], routes={})
        for suite, runner in (("tiny", run_tiny), ("ruler", run_ruler), ("latency", None)):
            progress(f"Loop trial {plan['method']} {label} {suite}", model=label)
            gc.collect()
            torch.cuda.empty_cache()
            torch.manual_seed(rest["seed"])
            engine, receipt, stats = load(label, folder, rest, tk, plan, routing)
            if "mix" in receipt:
                signature = receipt["mix"]["other_sha256"]
                if common is not None and signature != common:
                    raise ValueError("Uncontrolled weight drift")
                common = signature
            if arm.setdefault("receipt", receipt) != receipt:
                raise ValueError("Inconsistent reload")
            try:
                if runner is not None:
                    record_generation(engine, runner, tk, label, suite)
                    if not suite_complete(OUTPUT, label, suite):
                        raise RuntimeError("Incomplete suite")
                    scores = {
                        t: read(OUTPUT / label / f"{t}.json")["score"] for t in SUITE_RESULTS[suite]
                    }
                    arm.setdefault("scores", {}).update(scores)
                    if stats is not None:
                        arm["routes"][suite] = stats.summary()
                        scores.update(arm["routes"][suite])
                    step += 1
                    emit(
                        "probe_progress",
                        step=step,
                        model=label,
                        section=suite,
                        weights_gib=receipt["weights"] / 2**30,
                        **scores,
                    )
                else:
                    for batch, length in SCENARIOS:
                        if stats is not None:
                            stats.reset()
                        row = timed(engine, tk, batch, length, pool)
                        if stats is not None:
                            row["routing"] = stats.summary()
                        arm["timing"].append(row)
                        step += 1
                        emit(
                            "probe_progress",
                            step=step,
                            model=label,
                            section=suite,
                            batch=batch,
                            length=length,
                            decode_tps=row["decode_tokens_per_second"],
                            ttft_ms=row["ttft_p50_ms"],
                            peak_gib=row["scenario_peak_allocated_bytes"] / 2**30,
                            **row.get("routing", {}),
                        )
                atomic_json(ROOT / "runs/probe-partial.json", dict(models=results, step=step))
            finally:
                isolated(engine)
                del engine, stats
        verify_benchmark(OUTPUT / label, guard)
    if (
        step != len(results) * (len(SCENARIOS) + 2)
        or package_transfer.pending(rest, ROOT.parent) != folder
    ):
        raise RuntimeError("Incomplete paired comparison")
    verify_evaluation_files(rest)
    atomic_json(
        ROOT / "runs/probe-results.json",
        dict(
            models=results,
            gpu=torch.cuda.get_device_name(),
            trial=plan,
            manifest=PACKAGE,
            calibration=routing,
        ),
    )
    progress("Completed paired loop evaluation", complete=True)
    emit("probe_complete", step=step, models=len(results), examples=720 * len(results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    validate(cfg)
    tracking.start("loop-" + cfg["trial"]["method"])
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
