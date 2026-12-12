"""Independent fresh process for each variant of the shared-core storage study."""

import gc
import json
import hashlib
import argparse
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.evaluation.loader_probe import memory
from occ_distill.evaluation.paired_reasoning import read


def plan(pool):
    for length in (512, 4096, 16384, 32768):
        for batch in (1, 8, 32):
            rows = [pool[i * 1000 : i * 1000 + length] for i in range(batch)]
            if any(len(r) != length for r in rows):
                raise ValueError("Incomplete fixed prompt bank")
            yield length, batch, rows, 256, 3
    for length in (4096, 32768):
        yield length, 1, [pool[:length]], 2048, 1


def timing_variants(cfg):
    """Match the measurement order to the validated experiment, including the OCC control."""
    if "compression" not in cfg:
        raise ValueError("Missing compression profile")
    if "acceleration" in cfg:
        from occ_distill.evaluation import shared_accel

        sequence = shared_accel.LABELS
    elif "attribution" in cfg:
        from occ_distill.evaluation import attribution

        sequence = attribution.MEASURE
    elif "runtime" in cfg:
        from occ_distill.evaluation import runtime_trial

        sequence = runtime_trial.LABELS
    elif cfg["compression"] == {"Packed": "int8_shared"}:
        sequence = ("Loop", "Packed")
    elif cfg["compression"] in (
        {"Packed": "compiled_int8"},
        {"Packed": "shared_866"},
        {"Packed": "joint_lowbits"},
        {"Packed": "partitioned_bf16"},
    ):
        sequence = ("OCC", "Loop", "Packed")
    else:
        raise ValueError("Missing measurement plan")
    if not set(sequence).issubset(cfg["models"]):
        raise ValueError("Missing timing control")
    return tuple(sequence)


def run(cfg, label):
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.evaluation.latency import measure
    from occ_distill.evaluation.transfer_suite import validate, export_model

    validate(cfg)
    sequence = timing_variants(cfg)
    if label not in sequence:
        raise ValueError("Wrong pairing")
    if "attribution" in cfg:
        from occ_distill.evaluation import attribution
    if "runtime" in cfg:
        from occ_distill.evaluation import runtime_trial
    data_file = ROOT / "data/test.jsonl"
    if sha256(data_file) != cfg["evaluation_files"]["data/test.jsonl"]:
        raise ValueError("Different token bank")
    pool = [v for line in data_file.read_text().splitlines() for v in json.loads(line)["ids"]]
    result = read(ROOT / "runs/probe-results.json")["models"]["Packed"]["intervention"]
    source = cfg["models"][label]
    source_path = None if source is None else ROOT.parent / source["folder"]
    if source is not None and (
        source_path.resolve() != source_path
        or not source_path.is_relative_to(ROOT.parent)
        or any(
            sha256(source_path / key) != source[key]
            for key in ["training.pt", "channel-selection.json"]
        )
    ):
        raise ValueError("Trained checkpoint identity changed")
    path = ROOT / f"runs/throughput-{label}.json"
    if path.exists():
        raise FileExistsError(path)
    torch.manual_seed(2926)
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(
        (ROOT / "runs/model-path.txt").read_text().strip(), local_files_only=True
    )
    gc.collect()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    if before:
        raise ValueError("Need a fresh allocator per variant")
    torch.cuda.reset_peak_memory_stats()
    if "attribution" in cfg:
        obj = attribution.engine(cfg, label, ROOT, source_path)
    elif "runtime" in cfg:
        obj = runtime_trial.engine(cfg, label, ROOT, source_path)
    else:
        obj = Engine(ROOT) if source is None else Engine(ROOT, group="Full", checkpoint=source_path)
    try:
        loaded = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        if "acceleration" in cfg:
            from occ_distill.evaluation.shared_accel import apply

            arm = read(ROOT / "runs/probe-results.json")["models"][label]["intervention"]
            if arm is None:
                raise ValueError("Missing prior schedule receipt")
            apply(obj.model, cfg, label, arm)
        elif "attribution" in cfg:
            arm = read(ROOT / "runs/probe-results.json")["models"][label]["intervention"]
            if arm is None:
                raise ValueError("Missing quantization receipt")
            attribution.apply(obj.model, cfg, label, arm)
        elif "runtime" in cfg:
            arm = read(ROOT / "runs/probe-results.json")["models"][label]["intervention"]
            if arm is None:
                raise ValueError("Missing prior deployment receipt")
            runtime_trial.apply(obj.model, cfg, label, arm)
        elif label in ("Loop", "Packed") and "vocabulary" in cfg:
            from occ_distill.evaluation.vocab_export import export_vocab

            arm = read(ROOT / "runs/probe-results.json")["models"][label]["intervention"]
            export_vocab(obj.model, cfg, label, arm)
        elif label == "Packed":
            export_model(obj.model, cfg, result)
        storage = memory(obj.model)
        if (
            "runtime" not in cfg
            and "attribution" not in cfg
            and "acceleration" not in cfg
            and label != "OCC"
            and storage != result["after" if label == "Packed" else "before"]
        ):
            raise ValueError("Inconsistent storage")
        gc.collect()
        torch.cuda.empty_cache()
        out = dict(
            model=label,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            load_peak=loaded,
            packing_peak=torch.cuda.max_memory_allocated(),
            weight_bytes=storage,
            before=before,
            live=torch.cuda.memory_allocated(),
            rows=[],
        )
        for length, batch, prompts, count, repeats in plan(pool):
            observed = [
                p.occ_prefill_routes
                for p in obj.model.modules()
                if hasattr(p, "occ_prefill_routes")
            ]
            batched = (
                cfg.get("runtime", {}).get("cache") == "batched"
                and runtime_trial.mode(cfg, label) == "batched"
            )
            if len(observed) != (8 if batched else 0):
                raise ValueError("Unexpected attention switch")
            for route in observed:
                route.clear()
            row = dict(
                model=label,
                prompt_tokens=length,
                batch=batch,
                prompt_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
                **measure(obj, prompts, tokenizer, count, repeats),
            )
            if not row["finite_final_logits"] or not row["batch_released_before_reset"]:
                raise ValueError("Unstable timing trace")
            if batched:
                route = "grouped" if batch >= 8 else "standard"
                if any(seen != {route} for seen in observed):
                    raise ValueError("Missing or incorrect attention route")
                row["batched_layers"] = len(observed)
                row["batched_grouping"] = int(route == "grouped")
            out["rows"].append(row)
            atomic_json(path, out)
            step = len(cfg["models"]) + 14 * sequence.index(label) + len(out["rows"])
            tracking.log(
                {
                    **{k: v for k, v in row.items() if not k.endswith("samples_ms")},
                    "kind": f"core_latency/{label}/{batch}x{length}/{count}",
                    "step": step,
                }
            )
            emit(
                "probe_progress",
                step=step,
                model=label,
                phase="timing",
                examples=batch,
                speed=row["decode_tokens_per_second"],
                peak_gib=row["scenario_peak_allocated_bytes"] / 2**30,
                weights_gib=storage / 2**30,
            )
            print(
                "Timing", label, batch, length, count, row["decode_tokens_per_second"], flush=True
            )
    finally:
        obj.close()
    out["remaining"] = torch.cuda.memory_allocated()
    atomic_json(path, out)
    if label == "Packed":
        emit(
            "probe_complete",
            step=len(cfg["models"]) + 14 * len(sequence),
            models=len(cfg["models"]),
            examples=720 * len(cfg["models"]),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument(
        "--variant", choices=("OCC", "Loop", "Tuned", "Packed", "Direct"), required=True
    )
    args = parser.parse_args()
    tracking.start("core-timing-" + args.variant.lower())
    try:
        run(read(args.profile), args.variant)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
