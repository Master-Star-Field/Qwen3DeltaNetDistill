"""Audit low-rank capacity on two disjoint slices of training prompts only."""

import math
import argparse
from pathlib import Path
from statistics import median

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.evaluation.fold_bounds import RANKS, audit, collect
from occ_distill.evaluation.paired_reasoning import read, identities
from occ_distill.evaluation.core_intervention import bases
from occ_distill.evaluation.lowbit_calibration import SPEC, MANIFEST, split_prompts

PLAN = dict(
    ranks=list(RANKS),
    primary=64,
    per_episode=8,
    episodes=64,
    split="train",
    limit=256,
    groups=8,
    projections=48,
    quant_bits=[4, 6],
    max_median=0.10,
    max_map=0.25,
    signatures=SPEC["ids_sha256"],
)
PARENT = {
    "folder": "annekov_sid_noise_test_26/checkpoints/candidate-256",
    "training.pt": "5e79f84c1cf526f2e80cc98f22e0c58c491a847090de390448bb85257c5817cb",
    "channel-selection.json": "d21040ea309c4a99fc44ee2bb632eab4d391192dd2ff83c2d3a4e8bc415e8e32",
}
STORED = 6664313120


def validate(cfg):
    if (
        cfg["fold_study"] != PLAN
        or cfg["manifest_sha256"] != MANIFEST
        or cfg["active_groups"] != list(range(8))
        or cfg["models"] != {"OCC": None, "Loop": PARENT}
        or cfg["controls"]
        or cfg["seed"] != 2926
        or MANIFEST not in cfg["inputs"].values()
    ):
        raise ValueError("Unpinned projection-rank study")


def summary(rows):
    if (
        len(rows) != 48
        or len({r["name"] for r in rows}) != 48
        or any(r["ranks"] != list(RANKS) for r in rows)
    ):
        raise ValueError("Need all projections at all predefined ranks")
    size = sum(math.prod(r["shape"]) for r in rows)
    per_rank = sum(sum(r["shape"]) for r in rows)
    if size != 901775360:
        raise ValueError("Unexpected projection size")
    # Two INT8 offsets + two BF16 scales per 64 coordinates.
    fixed = STORED - size * 2 - size // 64 * 4
    gate = sum(3 * 3 * (r["shape"][1] + 1) * 2 for r in rows)
    result = []
    for i, rank in enumerate(RANKS):
        row = {"rank": rank, "bytes": fixed + rank * per_rank * 4, "plus_gate": gate}
        for tag in ("fit_error", "test_error", "fixed_lower", "moving_lower"):
            xx = [rec[tag][i] for rec in rows]
            if not all(t >= 0 and math.isfinite(t) for t in xx):
                raise ValueError("Bad residual")
            row[tag] = [median(xx), max(xx)]
        for label in ("test_error", "fixed_lower", "moving_lower"):
            med, hi = row[label]
            row[label + "_below"] = med <= PLAN["max_median"] and hi <= PLAN["max_map"]
        result.append(row)
    other = []
    for k, bits in enumerate((4, 6)):
        errors = [rec["quant_error"][k] for rec in rows]
        if not all(x >= 0 and math.isfinite(x) for x in errors):
            raise ValueError("Invalid recoding")
        other.append(
            dict(
                bits=bits,
                minimum_bytes=fixed + size * 2 * bits // 8 + size // 64 * 4,
                median=median(errors),
                maximum=max(errors),
            )
        )
    return dict(ranks=result, recode=other, coordinates=size, unchanged_bytes=fixed)


@torch.inference_mode()
def run(cfg):
    from occ_distill.evaluation.engine import Engine
    from occ_distill.data.holdout_guard import verify_inputs
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files
    from occ_distill.evaluation.loader_probe import memory

    validate(cfg)
    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, cfg)
    verify_evaluation_files(cfg)
    folder = ROOT.parent / ("loop-guarded-" + MANIFEST[:12])
    verify_inputs(folder, ROOT / "data/evaluation", model / "tokenizer.json", MANIFEST)
    train, held = split_prompts(folder)
    weights = identities(cfg, ROOT.parent)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    engine = Engine(ROOT, group="Full", checkpoint=weights["Loop"])
    try:
        layers = bases(engine.model)
        live = memory(engine.model)
        if live != STORED or len(layers) != 48:
            raise ValueError("Wrong student footprint or coverage")
        inputs = []
        for i, prompts in enumerate((train, held), 1):
            inputs.append(collect(engine, prompts, layers))
            emit(
                "probe_progress",
                step=i,
                model="Loop",
                phase="inputs",
                examples=len(prompts),
                tokens=sum(map(len, prompts)),
                rows_per_map=len(prompts) * PLAN["per_episode"],
            )
        rows = []
        for j, (name, projection) in enumerate(layers, 3):
            values = [projection.effective(k) for k in range(3)]
            rec = audit(values, inputs[0].pop(name), inputs[1].pop(name))
            rec["name"] = name
            rows.append(rec)
            emit(
                "probe_progress",
                step=j,
                model="Loop",
                phase="bounds",
                examples=512,
                rank64_test=rec["test_error"][1],
                rank64_fixed=rec["fixed_lower"][1],
                rank64_moving=rec["moving_lower"][1],
                int4_error=rec["quant_error"][0],
                int6_error=rec["quant_error"][1],
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
            print("Projection", j, name, rec["test_error"][1], rec["fixed_lower"][1], flush=True)
        control = summary(rows)
        report = dict(
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            weight_bytes=live,
            rows=rows,
            summary=control,
            peak_bytes=torch.cuda.max_memory_allocated(),
            plan=PLAN,
        )
        atomic_json(ROOT / "runs/probe-results.json", report)
        emit(
            "probe_complete",
            step=50,
            models=1,
            examples=128,
            median_rank64=control["ranks"][1]["test_error"][0],
            median_floor64=control["ranks"][1]["fixed_lower"][0],
        )
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    tracking.start("fold-probe")
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
