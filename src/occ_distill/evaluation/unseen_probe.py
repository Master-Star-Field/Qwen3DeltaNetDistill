"""Short paired evaluation on new external tasks without tuning on their answers."""

import gc
import argparse
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.data.unseen_pairs import COUNT, SUITES, metrics, prepare
from occ_distill.evaluation.loop_controls import apply_intervention
from occ_distill.evaluation.paired_reasoning import read, identities

MODES = {
    "Init": "initialize",
    "SharedGDN": "tie_gdn",
    "SharedFFN": "tie_ffn",
    "SharedBoth": "tie_both",
}
NAMES = ("OCC", "Init", "Loop", "SharedGDN", "SharedFFN", "SharedBoth")
SOURCE_SHA = "5e79f84c1cf526f2e80cc98f22e0c58c491a847090de390448bb85257c5817cb"
INPUT_SHA = "e469af333a27fed94d4aed2d669be6f99d1393dd752aae6badbe9766b0eb9be2"


def validate(cfg):
    plan = cfg["unseen"]
    if (
        cfg["active_groups"] != list(range(8))
        or cfg["models"].get("OCC") is not None
        or list(cfg["models"]) != ["OCC", "Loop"]
        or cfg["controls"] != MODES
        or cfg["models"]["Loop"]["training.pt"] != SOURCE_SHA
        or cfg["models"]["Loop"]["folder"] != "annekov_sid_noise_test_26/checkpoints/candidate-256"
        or cfg["seed"] != 2926
        or plan["arm"] != "A"
        or plan["batch"] != 16
        or plan["file_sha256"] != INPUT_SHA
        or plan["views"] != 512
        or plan["unique"] != 256
        or plan["tokens"] != 62264
    ):
        raise ValueError("Invalid unseen A design")


def checkpoints(cfg, series):
    if cfg["unseen"]["arm"] == "B":
        from occ_distill.evaluation.unseen_final import preflight

        preflight(cfg, series)
    else:
        validate(cfg)
    paths = identities(cfg, series)
    selection = read(paths["Loop"] / "channel-selection.json")
    if selection["schedules"] != {str(k): [0, 1, 2] for k in range(8)}:
        raise ValueError("Incomplete depth visits")
    return paths["Loop"], selection


def inputs(cfg, series, model, tk):
    plan = cfg["unseen"]
    if plan["arm"] not in ("A", "B", "C"):
        raise ValueError("Unknown sealed panel")
    src = series / ("transfer-unseen-" + plan["arm"]) / "unseen.json"
    if (
        src.resolve() != src
        or sha256(src) != plan["file_sha256"]
        or sha256(model / "tokenizer.json") != cfg["tokenizer_sha256"]
    ):
        raise ValueError("External data or tokenizer changed")
    entries, locks = prepare(
        read(src), plan["arm"], lambda text: tk.encode(text, add_special_tokens=False)
    )
    if any(v != plan[k] for k, v in locks.items()) or tk.pad_token_id is None:
        raise ValueError("Rendering changed")
    return entries


@torch.inference_mode()
def observations(logits, bank, labels):
    width = len(bank[0]["order"])
    choices = labels[:width]
    if (
        logits.ndim != 2
        or len(logits) != len(bank)
        or len(choices) != width
        or len(set(choices)) != width
        or min(choices) < 0
        or max(choices) >= logits.shape[1]
        or any(len(r["order"]) != width for r in bank)
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("Invalid letter logits")
    # The targets are consulted only after every forward in this batch has finished.
    top = logits.argmax(-1).tolist()
    values = logits[:, choices].float()
    selected = values.argmax(-1).tolist()
    mass = values.softmax(-1).tolist()
    results = []
    for row, raw, idx, vec, prob in zip(bank, top, selected, values.tolist(), mass, strict=True):
        results.append(
            dict(
                {k: v for k, v in row.items() if k != "ids"},
                logits=vec,
                predicted=idx,
                top_token=raw,
                off_list=raw not in choices,
                gold_mass=prob[row["answer"]],
            )
        )
    return results


@torch.inference_mode()
def suite_scores(engine, rows, labels, pad, batch):
    if (
        len(rows) != COUNT * 2
        or len({r["dataset"] for r in rows}) != 1
        or batch != 16
        or COUNT % batch
    ):
        raise ValueError("Unexpected external batch")
    # Keep both versions in matching slots, independent of the teacher's predictions.
    samples = [None] * len(rows)
    for view in range(2):
        subset = rows[view::2]
        for j in range(0, len(subset), batch):
            block = subset[j : j + batch]
            logits = engine.prefill([r["ids"] for r in block], 1, pad)
            result = observations(logits, block, labels)
            for k, rec in enumerate(result):
                samples[(j + k) * 2 + view] = rec
    return dict(records=samples, scores=metrics(samples))


def run(cfg):
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files

    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, cfg)
    verify_evaluation_files(cfg)
    folder, selection = checkpoints(cfg, ROOT.parent)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    tk = AutoTokenizer.from_pretrained(model, local_files_only=True)
    records = inputs(cfg, ROOT.parent, model, tk)
    labels = cfg["unseen"]["labels"]
    reports = {}
    step = 0
    names = NAMES
    if cfg["unseen"]["arm"] == "B":
        from occ_distill.evaluation.unseen_final import NAMES as final_names

        names = final_names
    for name in names:
        torch.manual_seed(cfg["seed"])
        if name == "Packed":
            from occ_distill.evaluation.unseen_final import packed_engine

            engine = packed_engine(cfg, ROOT, folder)
        elif name in ("OCC", "Init"):
            engine = Engine(ROOT)
        else:
            engine = Engine(ROOT, group="Full", checkpoint=folder)
        try:
            treatment = (
                apply_intervention(engine.model, selection, MODES[name]) if name in MODES else None
            )
            if name == "Packed":
                from occ_distill.evaluation.frozen_student import replay

                treatment = replay(engine.model, cfg)
            gc.collect()
            torch.cuda.empty_cache()
            scores = {}
            for suite in SUITES:
                rows = [r for r in records if r["dataset"] == suite]
                item = suite_scores(engine, rows, labels, tk.pad_token_id, cfg["unseen"]["batch"])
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
            reports[name] = dict(intervention=treatment, scores=scores)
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
    tracking.start("unseen-probe")
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
