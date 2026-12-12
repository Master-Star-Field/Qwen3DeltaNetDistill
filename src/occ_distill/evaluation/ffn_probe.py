"""Training-only FFN symmetry and whole-channel correction audit."""

import argparse
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.evaluation.ffn_match import COUNTS, METHODS, analyze, summary
from occ_distill.evaluation.fold_probe import PARENT, STORED
from occ_distill.evaluation.fold_bounds import collect
from occ_distill.evaluation.paired_reasoning import read, identities
from occ_distill.evaluation.core_intervention import bases
from occ_distill.evaluation.lowbit_calibration import SPEC, MANIFEST, split_prompts

PLAN = dict(
    signatures=SPEC["ids_sha256"],
    tokens=SPEC["tokens"],
    limit=SPEC["limit"],
    episodes=64,
    split="train",
    width=2560,
    hidden=9216,
    visits=3,
    groups=8,
    positions=8,
    methods=list(METHODS),
    ties_eighths=list(COUNTS),
    bits=[4, 6],
    max_median=0.10,
    max_group=0.25,
    ratio=0.75,
)


def validate(cfg):
    if (
        cfg["ffn_study"] != PLAN
        or cfg["manifest_sha256"] != MANIFEST
        or cfg["active_groups"] != list(range(8))
        or cfg["models"] != {"OCC": None, "Loop": PARENT}
        or cfg["controls"]
        or cfg["seed"] != 2926
        or MANIFEST not in cfg["inputs"].values()
        or set(cfg)
        != {
            "teacher_revision",
            "teacher_config_sha256",
            "teacher_index_sha256",
            "teacher_shards",
            "active_groups",
            "evaluation_files",
            "manifest_sha256",
            "tokenizer_sha256",
            "seed",
            "inputs",
            "models",
            "controls",
            "ffn_study",
        }
    ):
        raise ValueError("Unregistered FFN symmetry intervention")


def one(index, items, fit, hold):
    names = [f"{index}.{p}_proj" for p in ("gate", "up", "down")]
    for data in (fit, hold):
        for j in range(3):
            gate, up, down = (data[k][j] for k in names)
            if gate.shape != (512, 2560) or not torch.equal(gate, up) or down.shape != (512, 9216):
                raise ValueError("Wrong number of hidden states or different FFN inputs")
    values = []
    for j in range(3):
        g, u, d = (items[name].effective(j) for name in names)
        if any(v.dtype != torch.bfloat16 or not v.is_cuda for v in (g, u, d)) or g.shape != (
            9216,
            2560,
        ):
            raise ValueError("Unexpected projection format")
        values.append((g, u, d.T))
    result = analyze(values, fit[names[-1]], hold[names[-1]], hold[names[0]])
    result["layer"] = index
    result["precision"] = torch.get_float32_matmul_precision()
    return result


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
        layers = [
            (name, p)
            for name, p in bases(engine.model)
            if name.split(".")[-1] in ("gate_proj", "up_proj", "down_proj")
        ]
        live = memory(engine.model)
        if live != STORED or len(layers) != 24:
            raise ValueError("Changed student")
        inputs = []
        for i, prompts in enumerate((train, held), 1):
            inputs.append(collect(engine, prompts, layers, count=PLAN["positions"]))
            emit(
                "probe_progress",
                step=i,
                model="Loop",
                phase="inputs",
                examples=len(prompts),
                tokens=sum(map(len, prompts)),
                rows_per_map=len(prompts) * PLAN["positions"],
            )
        torch.set_float32_matmul_precision("highest")
        rows = []
        for i in range(8):
            rec = one(4 * i, dict(layers), *inputs)
            rows.append(rec)
            v = rec["methods"]
            emit(
                "probe_progress",
                step=i + 3,
                model="Loop",
                phase="matching",
                group=i,
                identity=v["original"]["relative"]["tie_2"],
                activation=v["activation"]["relative"]["tie_2"],
                distance=v["distance"]["relative"]["tie_2"],
                int4_original=v["original"]["relative"]["int4"],
                int4_distance=v["distance"]["relative"]["int4"],
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
        result = summary(rows)
        if memory(engine.model) != live:
            raise ValueError("Probe retained additional model storage")
        report = dict(
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            weight_bytes=live,
            rows=rows,
            summary=result,
            peak_bytes=torch.cuda.max_memory_allocated(),
            plan=PLAN,
        )
        atomic_json(ROOT / "runs/probe-results.json", report)
        emit(
            "probe_complete",
            step=10,
            models=1,
            examples=128,
            eligible=len(result["eligible"]),
            floor=result["floor"],
        )
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    tracking.start("ffn-probe")
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
