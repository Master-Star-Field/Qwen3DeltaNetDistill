"""RULER supplement. Previous benchmark scores and input files are read-only."""

import gc
import json
import hashlib
import argparse
from pathlib import Path
from statistics import mean

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.data.fresh_ruler import (
    BUDGETS,
    LENGTHS,
    VARIANTS,
    paired,
    strict,
    prepare,
    token_lock,
)
from occ_distill.data.holdout_guard import ruler_hashes
from occ_distill.evaluation.prompts import ruler_prompt
from occ_distill.evaluation.paired_reasoning import read, identities

WEIGHTS = {
    "Four": (5, [3, 4, 6, 7], "677c0f57a721184772cbf21160d7275083382f36f12bfd97e117217b85dbfe02"),
    "Loop": (
        26,
        list(range(8)),
        "5e79f84c1cf526f2e80cc98f22e0c58c491a847090de390448bb85257c5817cb",
    ),
}
NAMES = ("OCC", "Four", "Loop")
CONTROL_BUDGET = 24


def validate(cfg):
    plan = cfg["ruler_extension"]
    if (
        cfg["active_groups"] != list(range(8))
        or tuple(cfg["models"]) != NAMES
        or cfg["models"]["OCC"] is not None
        or cfg["controls"]
        or cfg["seed"] != 2926
        or plan["extension"]["rows"] != 120
        or plan["frequency"]["rows"] != 180
        or plan["answer_budget"] != CONTROL_BUDGET
        or plan["batch"] != 5
    ):
        raise ValueError("Unexpected extension profile")
    for name, (n, _, pin) in WEIGHTS.items():
        spec = cfg["models"][name]
        if (
            spec["folder"] != f"annekov_sid_noise_test_{n}/checkpoints/candidate-256"
            or spec["training.pt"] != pin
        ):
            raise ValueError("Incorrect student identity")


def checkpoints(cfg, series):
    validate(cfg)
    paths = {"OCC": None}
    for name, (_, scope, _) in WEIGHTS.items():
        spec = cfg["models"][name]
        paths[name] = identities(
            {"active_groups": scope, "models": {"OCC": None, name: spec}}, series
        )[name]
        selection = read(paths[name] / "channel-selection.json")
        if selection["variant"] != "loop_delta" or any(
            selection["schedules"][str(g)] != [0, 1, 2] for g in scope
        ):
            raise ValueError("Use full three-visit schedules")
    return paths


def inputs(cfg, series, old, model, tk):
    plan = cfg["ruler_extension"]
    folder = series / "transfer-ruler-41"
    if (
        folder.resolve() != folder
        or sha256(folder / "fresh-inputs.json") != plan["input_file"]
        or (folder / "fresh-inputs.json").resolve() != folder / "fresh-inputs.json"
    ):
        raise ValueError("Unpinned input manifest")
    ruler_hashes(old)
    meta, extension, frequency = prepare(
        folder, old, lambda text: tk.encode(text, add_special_tokens=False)
    )
    if meta["tokenizer"] != sha256(model / "tokenizer.json"):
        raise ValueError("Tokenizer changed")
    lock = token_lock(meta, extension, frequency, lambda row: ruler_prompt(tk, row))
    if any(v != plan[k] for k, v in lock.items()):
        raise ValueError("New prompt identity")
    return extension, frequency


def measures(records):
    if len(records) != 120 or len({r["id"] for r in records}) != 120:
        raise ValueError("Incomplete RULER extension")
    grouped = {}
    for t in BUDGETS:
        for n in LENGTHS:
            scores = [r["score"] for r in records if r["context_length"] == n and r["kind"] == t]
            if len(scores) != 10 or any(not 0 <= z <= 1 for z in scores):
                raise ValueError("Invalid stratum")
            grouped[f"{t}_{n}"] = mean(scores)
    return dict(overall=mean(grouped.values()), strata=grouped)


def evaluate(engine, tk, rows, budget=None, *, batch=5):
    if type(batch) is not int or batch not in (5, 10) or (budget is not None and batch != 5):
        raise ValueError("Unsupported verification batch")
    records = []
    for i in range(0, len(rows), batch):
        part = rows[i : i + batch]
        if len(part) != batch or any(
            t["context_length"] != part[0]["context_length"] for t in part
        ):
            raise ValueError("Mixed lengths or incomplete batch")
        max_new = budget or part[0]["budget"]
        if budget is None and any(r["budget"] != max_new for r in part):
            raise ValueError("Mixed generation budgets")
        prompts = [ruler_prompt(tk, t) for t in part]
        outputs = engine.generate(prompts, max_new, tk.pad_token_id, {tk.eos_token_id})
        for row, ids, out in zip(part, prompts, outputs, strict=True):
            if (
                not out
                or len(out) > max_new
                or tk.eos_token_id in out[:-1]
                or (len(out) < max_new and out[-1] != tk.eos_token_id)
            ):
                raise ValueError("Invalid output boundary")
            text = tk.decode(out, skip_special_tokens=True)
            data = {k: v for k, v in row.items() if k not in ("input", "answer_prefix")}
            data.update(
                prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                tokens=len(ids),
                generated=out,
                answer=text,
                complete=out[-1] == tk.eos_token_id,
            )
            if budget is None:
                data["score"] = mean(
                    float(answer.lower() in text.lower()) for answer in row["targets"]
                )
            else:
                data["prediction"] = strict(row, text, data["complete"])
                data["correct"] = data["prediction"] == row["target"]
            records.append(data)
        print(
            "Fresh RULER" if budget is None else "Count control",
            len(records),
            len(rows),
            flush=True,
        )
    return records


@torch.inference_mode()
def run(cfg):
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files

    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, cfg)
    verify_evaluation_files(cfg)
    weights = checkpoints(cfg, ROOT.parent)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    tk = AutoTokenizer.from_pretrained(model, local_files_only=True)
    recent, controls = inputs(cfg, ROOT.parent, ROOT / "data/evaluation", model, tk)
    # Keep both versions of every condition in the same position of equal-sized batches.
    batch = [
        t
        for length in LENGTHS
        for kind in VARIANTS
        for view in (0, 1)
        for t in controls
        if t["context_length"] == length and t["view"] == view and t["kind"] == kind
    ]
    if len(batch) != 180:
        raise ValueError("Incomplete frequency experiment")
    result = {}
    for index, name in enumerate(NAMES):
        engine = (
            Engine(ROOT) if name == "OCC" else Engine(ROOT, group="Full", checkpoint=weights[name])
        )
        try:
            records = evaluate(engine, tk, recent)
            info = measures(records)
            atomic_json(
                ROOT / f"runs/extension-{name}.json",
                dict(model=name, eos=tk.eos_token_id, scores=info, records=records),
            )
            emit(
                "probe_progress",
                step=2 * index + 1,
                model=name,
                section="extension",
                examples=120,
                accuracy=info["overall"],
                **info["strata"],
            )
            trial = evaluate(engine, tk, batch, budget=CONTROL_BUDGET)
            behavior = paired(trial)
            atomic_json(
                ROOT / f"runs/frequency-{name}.json",
                dict(model=name, eos=tk.eos_token_id, scores=behavior, records=trial),
            )
            emit(
                "probe_progress",
                step=2 * index + 2,
                model=name,
                section="frequency",
                examples=180,
                fraction_four=behavior["four_choices"] / 30,
                exact_pair=behavior["pairs_correct"] / 30,
                changed_direction=behavior["increasing"] / 30,
                invalid_fraction=behavior["invalid"] / 180,
            )
            result[name] = dict(extension=info, frequency=behavior)
        finally:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
    atomic_json(
        ROOT / "runs/probe-results.json",
        dict(models=result, design=cfg["ruler_extension"], gpu=torch.cuda.get_device_name()),
    )
    emit(
        "probe_complete",
        step=6,
        models=3,
        examples=300,
        difference=result["Loop"]["extension"]["overall"] - result["OCC"]["extension"]["overall"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    tracking.start("ruler-extension")
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
