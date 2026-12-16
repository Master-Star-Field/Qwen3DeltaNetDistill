"""Fresh long-context transfer for the exported artifact. Never updates or selects weights."""

import gc
import argparse
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.evaluation import package_io, fresh_ruler, package_probe
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.evaluation.loader_probe import memory
from occ_distill.evaluation.frozen_student import digest
from occ_distill.evaluation.paired_reasoning import read

INPUT = "cf7df69d2deed3e4c3a317186a46d3428384900b45ee4a3e5bdb13f447d8c214"
BANK = "e44bdfab3765724e88853bd72489e5b209e864c19e04e3e163fa45a8c4925a30"
NAMES = ("OCC", "Packed")


def validate(cfg):
    rest = {k: v for k, v in cfg.items() if k not in ("ruler_extension", "deployment")}
    package_probe.validate(rest)
    plan = cfg["ruler_extension"]
    if (
        not digest(cfg["deployment"])
        or plan["input_file"] != INPUT
        or plan["extension"] != dict(rows=120, tokens=2096493, sha256=BANK)
        or plan["answer_budget"] != 24
        or plan["batch"] != 5
        or set(plan) != {"input_file", "batch", "answer_budget", "extension", "frequency"}
    ):
        raise ValueError("Unpinned final long-context transfer")


def pending(cfg, series, *, source=50):
    """The original data, student checkpoint and scores are outside this folder."""
    validate(cfg)
    if type(source) is not int or source not in (50, 71):
        raise ValueError("Unregistered deployment slot")
    if source == 71 and (
        cfg["selection"]["cache"] != "prefix_arena"
        or (cfg["selection"]["candidate"], cfg["frozen"]["origin"]) not in ((48, 44), (60, 58))
    ):
        raise ValueError("Only a frozen compact supplement can use slot 71")
    folder = series / f"annekov_sid_noise_test_{source}" / "deployment"
    ready = folder / "READY"
    path = folder / "manifest.json"
    from occ_distill.runtime.io import sha256

    if (
        folder.resolve() != folder
        or ready.resolve() != ready
        or path.resolve() != path
        or ready.read_text(encoding="ascii") != cfg["deployment"] + "\n"
        or sha256(path) != cfg["deployment"]
    ):
        raise ValueError("Not the verified package")
    match(cfg, read(path))
    return folder


def match(cfg, meta):
    package_io.validate_meta(meta)
    if (
        meta["selection"] != cfg["selection"]["sha256"]
        or meta["cache"] != cfg["selection"]["cache"]
        or meta["frozen"] != cfg["frozen"]
    ):
        raise ValueError("Different artifact selection")


@torch.inference_mode()
def run(cfg, *, source=50):
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files

    folder = pending(cfg, ROOT.parent, source=source)
    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, cfg)
    verify_evaluation_files(cfg)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    tk = AutoTokenizer.from_pretrained(model, local_files_only=True)
    rows, _ = fresh_ruler.inputs(cfg, ROOT.parent, ROOT / "data/evaluation", model, tk)
    summary = {}
    for step, name in enumerate(NAMES, 1):
        if name == "OCC":
            engine = Engine(ROOT)
        else:
            body, meta = package_io.load(folder, cfg["deployment"])
            match(cfg, meta)
            if meta["vocab"]["pad"] != tk.pad_token_id or meta["vocab"]["eos"] != tk.eos_token_id:
                raise ValueError("Different rendering")
            engine = package_io.runtime(body, meta)
            del body
        try:
            weight = memory(engine.model)
            if weight != (8411502848 if step == 1 else cfg["frozen"]["receipt"]["after"]):
                raise ValueError("Different evaluated model")
            records = fresh_ruler.evaluate(engine, tk, rows)
            scores = fresh_ruler.measures(records)
            summary[name] = dict(weights=weight, scores=scores)
            atomic_json(
                ROOT / f"runs/extension-{name}.json",
                dict(model=name, eos=tk.eos_token_id, records=records, **summary[name]),
            )
            emit(
                "probe_progress",
                step=step,
                model=name,
                section="extension",
                examples=len(records),
                accuracy=scores["overall"],
                weights_gib=weight / 2**30,
                **scores["strata"],
            )
        finally:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
    atomic_json(
        ROOT / "runs/probe-results.json",
        dict(
            models=summary,
            gpu=torch.cuda.get_device_name(),
            selection=cfg["selection"],
            manifest=cfg["deployment"],
            bank=BANK,
        ),
    )
    emit(
        "probe_complete",
        step=2,
        models=2,
        difference=summary["Packed"]["scores"]["overall"] - summary["OCC"]["scores"]["overall"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--source", type=int, choices=(50, 71), default=50)
    args = parser.parse_args()
    tracking.start("package-transfer")
    try:
        run(read(args.profile), source=args.source)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
