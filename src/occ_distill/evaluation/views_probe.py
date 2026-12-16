"""Isolate the TTFT effect of head layout for #48. No training or benchmark selection."""

import gc
import json
import math
import time
import random
import hashlib
import argparse
from pathlib import Path
from statistics import median

import torch

from occ_distill.runtime import tracking
from occ_distill.evaluation import prefill_views, runtime_trial
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.evaluation.kv_layout import grouped
from occ_distill.evaluation.loader_probe import memory
from occ_distill.evaluation.paired_reasoning import read

PARENT = "c8353559504d4af3aca6eb1e88a0b3a7cba84e97be8fe67aaf219478327c0b47"
GRID = (512, 4096, 16384, 32768)
COSTS = ((256, 256), (512, 256), (4096, 256), (16384, 256), (32768, 256), (555, 43))
LABELS = ("serial", "view")
TRIAL = dict(
    source=48,
    grid=list(GRID),
    tokens=256,
    repeats=3,
    variants=list(LABELS),
    synthetic=[list(z) for z in COSTS],
    max_extra_mib=128,
    required_ratio=0.90,
)


def validate(cfg):
    raw = {k: v for k, v in cfg.items() if k != "views_trial"}
    if (
        cfg.get("views_trial") != TRIAL
        or hashlib.sha256(
            json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        != PARENT
    ):
        raise ValueError("Changed cache, teacher, compression, or input fixture")
    runtime_trial.validate(raw)
    return raw


def route(model, variant):
    layers = [layer.self_attn for layer in model.layers if layer.block_type == "full_attention"]
    if (
        model.training
        or len(layers) != 8
        or variant not in LABELS
        or any(
            p.training or p.num_key_value_groups != 4 or hasattr(p, "occ_single_views")
            for p in layers
        )
    ):
        raise ValueError("Expected eight frozen GQA layers")
    for p in layers:
        p.occ_single_views = variant == "view"
        p.occ_view_calls = 0
    return layers


@torch.inference_mode()
def kernel(s, t, padded, device="cuda", samples=7):
    gen = torch.Generator(device=device).manual_seed(s + 4922 + t)

    def x(h, n, transpose):
        args = dict(device=device, dtype=torch.bfloat16, generator=gen)
        return (
            torch.randn((1, n, h, 256), **args).transpose(1, 2)
            if transpose
            else torch.randn((1, h, n, 256), **args)
        )

    q = x(16, t, padded)
    k, v = [x(4, s, padded and t == s) for _ in range(2)]
    mask = (
        torch.arange(s, device=device)[None, :] <= torch.arange(s - t, s, device=device)[:, None]
    ).view(1, 1, t, s)
    if padded:
        mask[:, :, :, :53] = False
        k[:, :, :, ::32].mul_(4)
    functions = dict(serial=grouped, view=prefill_views.attention)
    a, b = [f(q, k, v, mask, scale=0.0625) for f in functions.values()]
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Non-finite synthetic projection")
    mismatch = int((a.view(torch.int16) != b.view(torch.int16)).sum())
    relative = float((b - a).float().norm() / a.float().norm().clamp_min(1.0e-9))
    del a, b
    stats = {m: [] for m in LABELS}
    mem = {m: [] for m in LABELS}
    shuffle = random.Random(5411 + s + int(padded))
    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    for _ in range(samples):
        order = list(LABELS)
        shuffle.shuffle(order)
        for label in order:
            torch.cuda.reset_peak_memory_stats()
            timer = time.perf_counter()
            result = functions[label](q, k, v, mask, scale=0.0625)
            torch.cuda.synchronize()
            stats[label].append(1000 * (time.perf_counter() - timer))
            mem[label].append(torch.cuda.max_memory_allocated() - start)
            del result
    return dict(
        seq=s, width=t, pad=padded, samples_ms=stats, scratch=mem, bits=mismatch, relative=relative
    )


def check_tokens(row):
    all_ids = row["tokens"]
    if len(all_ids) != 3 or any(
        len(ids) != 1
        or len(ids[0]) != 256
        or any(type(t) is not int or not 0 <= t < 248320 for t in ids[0])
        for ids in all_ids
    ):
        raise ValueError("Expected full continuations for all repeats")
    return all_ids[0][0]


def compare(serial, view):
    if [v["variant"] for v in (serial, view)] != list(LABELS) or any(
        serial[k] != view[k] for k in ("receipt", "weight_bytes", "gpu", "torch", "tile")
    ):
        raise ValueError("Mismatched hardware or weights")
    if len(serial["kernels"]) != 12 or view["kernels"]:
        raise ValueError("Missing or repeated operator check")
    rows = []
    for n, a, b in zip(GRID, serial["rows"], view["rows"], strict=True):
        if a["prompt_sha256"] != b["prompt_sha256"] or any(
            x["prompt_tokens"] != n
            or x["batch"] != 1
            or x["repetitions"] != 3
            or not x["finite_final_logits"]
            or x["generated_tokens_per_request"] != 256
            or x["calls"] != [i * 4 * (n // 256)] * 8
            for i, x in enumerate((a, b))
        ):
            raise ValueError("Incorrect geometry or dispatch")
        first, second = check_tokens(a), check_tokens(b)
        changed = sum(v[0] != first for x in (a, b) for v in x["tokens"])
        ratio = b["ttft_p50_ms"] / a["ttft_p50_ms"]
        delta = b["scenario_peak_allocated_bytes"] - a["scenario_peak_allocated_bytes"]
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError("Invalid latency measurement")
        rows.append(
            dict(
                prompt_tokens=n,
                changed=changed,
                ttft_ratio=ratio,
                extra_bytes=delta,
                common=next((i for i in range(256) if first[i] != second[i]), 256),
            )
        )
    exact = all(v["bits"] == 0 and v["relative"] == 0 for v in serial["kernels"])
    usable = exact and all(r["changed"] == 0 and r["extra_bytes"] <= 128 * 2**20 for r in rows)
    usable = usable and rows[-2]["ttft_ratio"] <= 1 and rows[-1]["ttft_ratio"] <= 0.9
    return dict(
        rows=rows, bitwise=exact, eligible=usable, median=median(r["ttft_ratio"] for r in rows)
    )


def run(cfg, label):
    from transformers import AutoTokenizer

    from occ_distill.evaluation.latency import measure
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files

    raw = validate(cfg)
    if label not in LABELS:
        raise ValueError("Unknown attention comparison")
    source_identity(Path((ROOT / "runs/model-path.txt").read_text().strip()), raw)
    verify_evaluation_files(raw)
    folders = runtime_trial.paths(raw, ROOT.parent)
    data_file = ROOT / "data/test.jsonl"
    if sha256(data_file) != raw["evaluation_files"]["data/test.jsonl"]:
        raise ValueError("Different token bank")
    pool = [v for line in data_file.read_text().splitlines() for v in json.loads(line)["ids"]]
    if len(pool) < max(GRID):
        raise ValueError("Insufficient input")
    torch.manual_seed(2926)
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(
        (ROOT / "runs/model-path.txt").read_text().strip(), local_files_only=True
    )
    out = ROOT / f"runs/kv-{label}.json"
    if out.exists():
        raise FileExistsError(out)
    kernels = (
        [kernel(s, t, p) for s, t in COSTS for p in (False, True)] if label == "serial" else []
    )
    gc.collect()
    torch.cuda.empty_cache()
    idle = torch.cuda.memory_allocated()
    if idle:
        raise ValueError("Unreleased allocation prior to model load")
    obj = runtime_trial.engine(raw, "Packed", ROOT, folders["Packed"])
    try:
        receipt = runtime_trial.apply(obj.model, raw, "Packed")
        if obj.prefill_tokens != 256 or not obj.fixed_workspace:
            raise ValueError("Unexpected prefill configuration")
        layers = route(obj.model, label)
        report = dict(
            variant=label,
            kernels=kernels,
            receipt=receipt,
            weight_bytes=memory(obj.model),
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            tile=obj.prefill_tokens,
            rows=[],
        )
        for length in GRID:
            for layer in layers:
                layer.occ_view_calls = 0
            prompts = [pool[:length]]
            tokens = []
            stats = measure(obj, prompts, tokenizer, 256, 3, token_log=tokens)
            row = dict(
                model=label,
                tokens=tokens,
                prompt_tokens=length,
                batch=1,
                prompt_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
                calls=[layer.occ_view_calls for layer in layers],
                **stats,
            )
            check_tokens(row)
            report["rows"].append(row)
            atomic_json(out, report)
            step = LABELS.index(label) * len(GRID) + len(report["rows"])
            emit(
                "probe_progress",
                step=step,
                model=label,
                phase="timing",
                examples=1,
                speed=stats["decode_tokens_per_second"],
                peak_gib=stats["scenario_peak_allocated_bytes"] / 2**30,
                ttft=stats["ttft_p50_ms"],
                cache_gib=stats["kv_reserved_bytes"] / 2**30,
            )
    finally:
        obj.close()
    if label == "view":
        results = compare(*(read(ROOT / f"runs/kv-{m}.json") for m in LABELS))
        atomic_json(ROOT / "runs/probe-results.json", results)
        emit("probe_complete", models=1, step=8, examples=24, eligible=int(results["eligible"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--variant", choices=LABELS, required=True)
    args = parser.parse_args()
    tracking.start("cache-" + args.variant)
    try:
        run(read(args.profile), args.variant)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
