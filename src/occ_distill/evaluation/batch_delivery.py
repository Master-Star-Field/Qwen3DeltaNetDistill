"""Check real prompts above the deployment's grouped attention threshold."""

import gc
import argparse
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.evaluation import kv_layout, package_io, fresh_ruler, package_transfer
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.evaluation.loader_probe import memory
from occ_distill.evaluation.paired_reasoning import read

PIN = "cccd255943c17f599ca797c2cdffc07c927f752cb6c03b3f09c6860b5a95ea63"
ARMS = ("OCC", "Loop", "Packed")
BATCH = 10


def profile(cfg):
    frozen = {k: v for k, v in cfg.items() if k != "repeat_batch"}
    package_transfer.validate(frozen)
    if (
        cfg["selection"] != dict(candidate=57, cache="batched", sha256=PIN)
        or type(cfg.get("repeat_batch")) is not int
        or cfg["repeat_batch"] != BATCH
        or cfg["frozen"]["origin"] != 44
    ):
        raise ValueError("This audit only applies to the selected batch-aware model")
    return frozen


def check_modules(engine, name):
    optimized = name == "Packed"
    modules = [b.self_attn for b in engine.model.layers if b.block_type == "full_attention"]
    key = kv_layout.BATCHED_KEY if optimized else "sdpa"
    if (
        name not in ARMS
        or engine.prefill_layout != ("batched" if optimized else "standard")
        or engine.cache_quantum != 2048
        or engine.prefill_tokens != 256
        or len(modules) != 8
        or len({id(m) for m in modules}) != 8
        or any(
            m.training
            or m.config._attn_implementation != key
            or hasattr(m, "occ_prefill_routes") != optimized
            for m in modules
        )
    ):
        raise ValueError("Unexpected attention implementation")
    return modules


def evaluate(engine, tk, rows, name):
    """Check all layers on every prompt group, without timing the instrumentation."""
    modules = check_modules(engine, name)
    records, routes = [], []
    if len(rows) != 120 or len({r["id"] for r in rows}) != 120:
        raise ValueError("Need the full deployment test")
    for start in range(0, len(rows), BATCH):
        part = rows[start : start + BATCH]
        if len({(r["context_length"], r["kind"]) for r in part}) != 1:
            raise ValueError("Mixed stratum")
        if name == "Packed":
            for m in modules:
                m.occ_prefill_routes.clear()
        group = fresh_ruler.evaluate(engine, tk, part, batch=BATCH)
        if len(group) != BATCH or [r["id"] for r in group] != [r["id"] for r in part]:
            raise ValueError("Incomplete output")
        seen = [sorted(getattr(m, "occ_prefill_routes", set())) for m in modules]
        expected = ["grouped"] if name == "Packed" else []
        if any(m != expected for m in seen):
            raise ValueError("Unexpected or unused branch")
        routes.append(
            dict(
                batch=BATCH,
                kind=part[0]["kind"],
                length=part[0]["context_length"],
                layers=seen,
                implementation=modules[0].config._attn_implementation,
            )
        )
        records.extend(group)
    return records, routes


def load_engine(name, folder, cfg, tk):
    if name not in ARMS:
        raise ValueError("Unknown control")
    if name == "OCC":
        from occ_distill.evaluation.engine import Engine

        return Engine(ROOT), None
    model, meta = package_io.load(folder, cfg["deployment"], verify_tensors=True)
    package_transfer.match(cfg, meta)
    if meta["vocab"]["pad"] != tk.pad_token_id or meta["vocab"]["eos"] != tk.eos_token_id:
        raise ValueError("Different tokenization")
    # Change only the execution mode after checking the exact immutable manifest.
    override = dict(meta, cache="native") if name == "Loop" else meta
    return package_io.runtime(model, override), meta["tensor_sha256"]


@torch.inference_mode()
def run(cfg):
    from transformers import AutoTokenizer

    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files

    frozen = profile(cfg)
    folder = package_transfer.pending(frozen, ROOT.parent)
    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, frozen)
    verify_evaluation_files(frozen)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    tk = AutoTokenizer.from_pretrained(model, local_files_only=True)
    rows, _ = fresh_ruler.inputs(frozen, ROOT.parent, ROOT / "data/evaluation", model, tk)
    summary = {}
    for step, name in enumerate(ARMS, 1):
        engine, identity = load_engine(name, folder, frozen, tk)
        try:
            weight = memory(engine.model)
            if weight != (8411502848 if step == 1 else frozen["frozen"]["receipt"]["after"]):
                raise ValueError("Changed weights")
            records, routes = evaluate(engine, tk, rows, name)
            scores = fresh_ruler.measures(records)
            summary[name] = dict(weights=weight, scores=scores)
            atomic_json(
                ROOT / f"runs/extension-{name}.json",
                dict(
                    model=name,
                    eos=tk.eos_token_id,
                    records=records,
                    **summary[name],
                    routes=routes,
                    tensor_sha256=identity,
                ),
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
            bank=package_transfer.BANK,
            batch=BATCH,
        ),
    )
    emit(
        "probe_complete",
        step=3,
        models=3,
        difference=summary["Packed"]["scores"]["overall"] - summary["OCC"]["scores"]["overall"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    args = parser.parse_args()
    tracking.start("batch-delivery")
    try:
        run(read(args.profile))
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
