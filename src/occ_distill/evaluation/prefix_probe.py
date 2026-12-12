"""Hold weights and prefill layout fixed while compressing immutable prompt tiles."""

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
from occ_distill.evaluation.kv_probe import GRID, BUDGET, REPEATS, prompts
from occ_distill.evaluation.paired_reasoning import read, identities

VARIANTS = {"bounded": ("grouped", 128), "kv8": ("fused", 128)}
DESIGN = dict(
    variants={k: list(v) for k, v in VARIANTS.items()},
    grid=[list(t) for t in GRID],
    generated=BUDGET,
    repeats=REPEATS,
    group=64,
    format="int8-asymmetric-axes-bf16-scale",
    activation="completed-prompt-tiles",
    profile="eight",
    peak_save_gib=12,
    min_speed=0.90,
    max_ttft=1.50,
)
SOURCE = {
    "folder": "annekov_sid_noise_test_26/checkpoints/candidate-256",
    "training.pt": "5e79f84c1cf526f2e80cc98f22e0c58c491a847090de390448bb85257c5817cb",
    "channel-selection.json": "d21040ea309c4a99fc44ee2bb632eab4d391192dd2ff83c2d3a4e8bc415e8e32",
}


def validate(cfg):
    if (
        cfg["prefix_study"] != DESIGN
        or cfg["seed"] != 2926
        or cfg["active_groups"] != list(range(8))
        or list(cfg["models"]) != ["OCC", "Loop", "KV8"]
        or cfg["models"] != {"OCC": None, "Loop": SOURCE, "KV8": SOURCE}
        or cfg["controls"] != {}
    ):
        raise ValueError("Unpinned frozen-prefix experiment")


def bytes_for(batch, tokens, length, label):
    # 8 attention layers x 4 KV heads x 256 features; K and V are BF16
    # except for the prefix, with one BF16 scale per 64 INT8 entries.
    if label not in VARIANTS or min(batch, tokens, length) <= 0 or tokens < length:
        raise ValueError("Invalid memory geometry")
    sealed = 0 if label == "bounded" else length // 64 * 64
    return batch * 8 * 4 * 256 * (4 * (tokens - sealed) + 2 * sealed + 4 * (sealed // 64))


def compare(rows):
    if list(rows) != list(VARIANTS) or any(len(v) != len(GRID) for v in rows.values()):
        raise ValueError("Incomplete attention study")
    result = {}
    for name in VARIANTS:
        comparisons = []
        for case, a, r in zip(GRID, rows["bounded"], rows[name], strict=True):
            length, batch, delta = case
            if (
                r["case"] != list(case)
                or r["prompt_sha256"] != a["prompt_sha256"]
                or r["capacity_tokens"]
                != math.ceil((length + BUDGET) / VARIANTS[name][1]) * VARIANTS[name][1]
                or r["kv_reserved_bytes"] != bytes_for(batch, r["capacity_tokens"], length, name)
                or r["kv_used_bytes"] != bytes_for(batch, length + BUDGET - 1, length, name)
                or r["recurrent_bytes"] != a["recurrent_bytes"]
                or (name == "kv8" and r.get("kv_prefix_tokens") != length // 64 * 64)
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
                    common=median(prefix),
                    replay_changes=sum(x != y for x, y in zip(*r["tokens"], strict=True)),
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
    s = result["kv8"]
    s["performance_gate"] = bool(
        s["rows"][-1]["saved"] >= DESIGN["peak_save_gib"] * 2**30
        and s["speed"] >= DESIGN["min_speed"]
        and s["ttft"] <= DESIGN["max_ttft"]
    )
    return result


def run(cfg, label):
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.evaluation.latency import measure
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files
    from occ_distill.evaluation.loader_probe import memory
    from occ_distill.evaluation.prefix_engine import PrefixEngine

    validate(cfg)
    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, cfg)
    verify_evaluation_files(cfg)
    folders = identities(cfg, ROOT.parent)
    data_file = ROOT / "data/test.jsonl"
    if sha256(data_file) != cfg["evaluation_files"]["data/test.jsonl"]:
        raise ValueError("Unexpected token bank")
    pool = [item for line in data_file.read_text().splitlines() for item in json.loads(line)["ids"]]
    out = ROOT / f"runs/prefix-{label}.json"
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    layout, quantum = VARIANTS[label]
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.memory_allocated():
        raise ValueError("Fresh process required")
    engine = (
        PrefixEngine(ROOT, checkpoint=folders["Loop"], backend="fused")
        if label == "kv8"
        else Engine(
            ROOT,
            group="Full",
            checkpoint=folders["Loop"],
            cache_quantum=quantum,
            prefill_layout=layout,
        )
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
        for case in GRID:
            seq = prompts(pool, *case)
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
            report["rows"].append(row)
            atomic_json(out, report)
            step = 3 + list(VARIANTS).index(label) * len(GRID) + len(report["rows"])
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
    if label == "kv8":
        all_data = {name: read(ROOT / f"runs/prefix-{name}.json") for name in VARIANTS}
        if len({(e["weight_bytes"], e["gpu"], e["torch"]) for e in all_data.values()}) != 1:
            raise ValueError("Hardware or weights changed")
        result = compare({n: v["rows"] for n, v in all_data.items()})
        atomic_json(ROOT / "runs/prefix-results.json", result)
        emit(
            "probe_complete",
            step=3 + len(GRID) * len(VARIANTS),
            models=3,
            examples=720 * 3 + sum(v[1] for v in GRID) * REPEATS * len(VARIANTS),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--variant", choices=list(VARIANTS), required=True)
    args = parser.parse_args()
    tracking.start("cache-" + args.variant)
    try:
        run(read(args.profile), args.variant)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
