"""Separate full-model effects of avoiding K/V expansion and reducing excess capacity."""

import gc
import json
import math
import hashlib
import argparse
from pathlib import Path
from statistics import median

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.evaluation.paired_reasoning import read, identities

VARIANTS = {
    "standard": ("standard", 2048),
    "grouped": ("grouped", 2048),
    "bounded": ("grouped", 128),
}
GRID = ((512, 1, 0), (4096, 8, 0), (4096, 8, 29), (32768, 1, 0), (32768, 32, 0))
BUDGET = 256
REPEATS = 2
DESIGN = dict(
    variants={k: list(v) for k, v in VARIANTS.items()},
    grid=[list(t) for t in GRID],
    generated=BUDGET,
    repeats=REPEATS,
)


BATCHED = {"standard": ("standard", 2048), "batched": ("batched", 2048)}
EXTRA = {(8192, 4, 29): 17, (16384, 8, 0): 137, (8192, 16, 0): 73}
EXTENDED = (*GRID[:-1], *EXTRA, GRID[-1])
ADAPTIVE = dict(
    variants={k: list(v) for k, v in BATCHED.items()},
    grid=[list(t) for t in EXTENDED],
    offsets=[EXTRA.get(k, 0) for k in EXTENDED],
    threshold=8,
    generated=BUDGET,
    repeats=REPEATS,
)


def settings(study):
    if study == "kv_probe":
        return GRID, VARIANTS, DESIGN
    if study == "kv_batched":
        return EXTENDED, BATCHED, ADAPTIVE
    raise ValueError("Unknown cache study")


def validate(cfg, study="kv_probe"):
    _, _, plan = settings(study)
    if (
        cfg["kv"] != plan
        or cfg["seed"] != 2926
        or cfg["active_groups"] != [3, 4, 6, 7]
        or list(cfg["models"]) != ["OCC", "Loop"]
        or cfg["models"]["OCC"] is not None
        or cfg["models"]["Loop"]["folder"] != "annekov_sid_noise_test_5/checkpoints/candidate-256"
        or cfg["models"]["Loop"]["training.pt"]
        != "677c0f57a721184772cbf21160d7275083382f36f12bfd97e117217b85dbfe02"
    ):
        raise ValueError("Unpinned cache experiment")


def prompts(pool, length, batch, delta):
    values = [pool[i * 1000 : i * 1000 + length - i * delta] for i in range(batch)]
    if not values or any(len(row) != length - i * delta or not row for i, row in enumerate(values)):
        raise ValueError("Short token source")
    return values


def compare(rows, study="kv_probe"):
    grid, variants, _ = settings(study)
    if list(rows) != list(variants) or any(len(v) != len(grid) for v in rows.values()):
        raise ValueError("Incomplete attention study")
    result = {}
    for name in variants:
        comparisons = []
        for case, a, r in zip(grid, rows["standard"], rows[name], strict=True):
            length, batch, delta = case
            if (
                r["case"] != list(case)
                or r["prompt_sha256"] != a["prompt_sha256"]
                or r["capacity_tokens"]
                != math.ceil((length + BUDGET) / variants[name][1]) * variants[name][1]
                or r["kv_reserved_bytes"] * a["capacity_tokens"]
                != a["kv_reserved_bytes"] * r["capacity_tokens"]
                or r["recurrent_bytes"] != a["recurrent_bytes"]
                or r["kv_used_bytes"] != a["kv_used_bytes"]
                or not r["batch_released_before_reset"]
                or r["graph_already_captured"]
                or not r["finite_final_logits"]
                or r["scenario_peak_allocated_bytes"]
                != max(
                    r[k]
                    for k in (
                        "peak_allocated_bytes",
                        "warmup_prefill_peak_bytes",
                        "capture_peak_bytes",
                        "warmup_decode_peak_bytes",
                    )
                )
                or r["generated_tokens_per_request"] != BUDGET
                or r["repetitions"] != REPEATS
                or len(r["tokens"]) != REPEATS
                or any(len(x) != batch for x in r["tokens"])
                or any(len(seq) != BUDGET for x in r["tokens"] for seq in x)
            ):
                raise ValueError("Changed evaluation or memory geometry")
            if study == "kv_batched":
                path = "grouped" if batch >= 8 else "standard"
                if (name == "batched" and r.get("routes") != [path] * 8) or "routes" in a:
                    raise ValueError("Unexpected attention dispatch record")
            ref = a["tokens"][0]
            prefix = []
            for sample in r["tokens"]:
                for left, right in zip(ref, sample, strict=True):
                    prefix.append(
                        next(
                            (i for i, (u, t) in enumerate(zip(left, right, strict=True)) if u != t),
                            BUDGET,
                        )
                    )
            comparisons.append(
                dict(
                    case=list(case),
                    changed=sum(k < BUDGET for k in prefix),
                    earliest=min(prefix),
                    saved=a["scenario_peak_allocated_bytes"] - r["scenario_peak_allocated_bytes"],
                    saved_cache=a["kv_reserved_bytes"] - r["kv_reserved_bytes"],
                    speed=r["decode_tokens_per_second"] / a["decode_tokens_per_second"],
                    ttft=r["ttft_p50_ms"] / a["ttft_p50_ms"],
                )
            )
        result[name] = dict(
            rows=comparisons,
            changed=sum(a["changed"] for a in comparisons),
            speed=median(a["speed"] for a in comparisons),
            ttft=median(a["ttft"] for a in comparisons),
        )
    reliable = result["standard"]["changed"] == 0
    for s in result.values():
        s["eligible"] = bool(
            reliable
            and s["changed"] == 0
            and s["rows"][-1]["saved"] >= 8 * 2**30
            and s["speed"] >= 0.95
            and s["ttft"] <= 1.10
            and max(a["ttft"] for a in s["rows"]) <= 1.25
        )
    if study == "kv_batched":
        for summary in result.values():
            previous = [r for r in summary["rows"] if tuple(r["case"]) in GRID]
            if len(previous) != len(GRID):
                raise ValueError("Missing original profiles")
            summary["prior_eligible"] = bool(
                reliable
                and all(r["changed"] == 0 and r["ttft"] <= 1.25 for r in previous)
                and previous[-1]["saved"] >= 8 * 2**30
                and median(r["speed"] for r in previous) >= 0.95
                and median(r["ttft"] for r in previous) <= 1.10
            )
            summary["eligible"] &= summary["prior_eligible"]
    return result


def run(cfg, label, study="kv_probe"):
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.evaluation.latency import measure
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files
    from occ_distill.evaluation.loader_probe import memory

    validate(cfg, study)
    grid, variants, _ = settings(study)
    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, cfg)
    verify_evaluation_files(cfg)
    folders = identities(cfg, ROOT.parent)
    data_file = ROOT / "data/test.jsonl"
    if sha256(data_file) != cfg["evaluation_files"]["data/test.jsonl"]:
        raise ValueError("Unexpected token bank")
    pool = [item for line in data_file.read_text().splitlines() for item in json.loads(line)["ids"]]
    out = ROOT / f"runs/kv-{label}.json"
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    layout, quantum = variants[label]
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.memory_allocated():
        raise ValueError("Fresh process required")
    engine = Engine(
        ROOT, group="Full", checkpoint=folders["Loop"], cache_quantum=quantum, prefill_layout=layout
    )
    report = dict(
        label=label,
        layout=layout,
        quantum=quantum,
        weight_bytes=memory(engine.model),
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        rows=[],
    )
    try:
        for case in grid:
            seq = prompts(pool[EXTRA.get(case, 0) :], *case)
            routers = [
                v.occ_prefill_routes
                for v in engine.model.modules()
                if hasattr(v, "occ_prefill_routes")
            ]
            if len(routers) != (8 if label == "batched" else 0):
                raise ValueError("Missing or leaked batch-aware attention")
            for r in routers:
                r.clear()
            answers = []
            stats = measure(engine, seq, tokenizer, BUDGET, REPEATS, token_log=answers)
            row = dict(
                model="Loop",
                case=list(case),
                prompt_tokens=case[0],
                batch=case[1],
                prompt_sha256=hashlib.sha256(json.dumps(seq).encode()).hexdigest(),
                tokens=answers,
                **stats,
            )
            if routers:
                route = "grouped" if case[1] >= 8 else "standard"
                if not all(r == {route} for r in routers):
                    raise ValueError("Unexpected attention dispatch")
                row["routes"] = [next(iter(r)) for r in routers]
            report["rows"].append(row)
            atomic_json(out, report)
            step = list(variants).index(label) * len(grid) + len(report["rows"])
            emit(
                "probe_progress",
                step=step,
                model=label,
                phase="timing",
                examples=case[1],
                speed=row["decode_tokens_per_second"],
                peak_gib=row["scenario_peak_allocated_bytes"] / 2**30,
                ttft=row["ttft_p50_ms"],
                cache_gib=row["kv_reserved_bytes"] / 2**30,
            )
            print("Timing", label, case, row["decode_tokens_per_second"], flush=True)
    finally:
        engine.close()
    if label == list(variants)[-1]:
        all_data = {name: read(ROOT / f"runs/kv-{name}.json") for name in variants}
        if len({(e["weight_bytes"], e["gpu"], e["torch"]) for e in all_data.values()}) != 1:
            raise ValueError("Hardware or weights changed")
        result = compare({n: v["rows"] for n, v in all_data.items()}, study)
        atomic_json(ROOT / "runs/probe-results.json", result)
        emit(
            "probe_complete",
            step=len(grid) * len(variants),
            models=1,
            examples=sum(v[1] for v in grid) * REPEATS * len(variants),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--study", choices=("kv_probe", "kv_batched"), default="kv_probe")
    parser.add_argument("--variant", choices=list(VARIANTS | BATCHED), required=True)
    args = parser.parse_args()
    if args.variant not in settings(args.study)[1]:
        raise ValueError("Variant outside selected study")
    tracking.start("cache-" + args.variant)
    try:
        run(read(args.profile), args.variant, args.study)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
