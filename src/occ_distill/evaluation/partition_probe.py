"""Shape-dependent screening, then an independent paired end-to-end decode test.

No model updates. Every accepted micro-kernel must pass numerical checks on all
matching projections. A local win never enables a new production inference path.
"""

import gc
import json
import math
import time
import argparse
import statistics
from pathlib import Path
from collections import defaultdict

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.paths import ROOT
from occ_distill.runtime.events import emit
from occ_distill.models.loop_delta import LoopLinear
from occ_distill.models.loop_decode import project, configure
from occ_distill.data.diagnostic_pairs import verify_pairs
from occ_distill.models.loop_partition import layouts, selected, permitted, scratch_bytes
from occ_distill.evaluation.capture_streams import capture_stream
from occ_distill.evaluation.paired_reasoning import read, prompts, identities
from occ_distill.evaluation.loop_decode_probe import stats, replay, validate_projections


def choose(records, threshold=1.03):
    """Use a margin against the faster of two native measurements."""
    if threshold < 1:
        raise ValueError("Invalid screening margin")
    reference = min(records[x]["us"] for x in ("native_first", "native_last"))
    if not math.isfinite(reference) or reference <= 0:
        raise ValueError("Invalid reference")
    candidates = [
        (v["us"], k)
        for k, v in records.items()
        if not k.startswith("native_")
        and v.get("valid")
        and v["relative_l2"] <= 0.002
        and 0 < v["us"] < reference / threshold
    ]
    return min(candidates)[1] if candidates else "native"


def end_gate(records, accuracy):
    """Reject noisy decisions, allocation regressions and order-specific wins."""

    def sample(tag):
        return [z for r in records[tag] for z in r["samples_ms"]]

    if set(records) != {"native", "chosen"} or any(len(records[k]) != 2 for k in records):
        raise ValueError("Expected two independent timing orders")
    a, b = sample("native"), sample("chosen")
    if len(a) != len(b) or len(a) < 10 or not all(math.isfinite(x) and x > 0 for x in a + b):
        raise ValueError("Invalid latency readings")
    if not accuracy or not all(
        math.isfinite(v[k]) for v in accuracy for k in ("kl", "agreement", "max_abs_logit")
    ):
        raise ValueError("Invalid logit evidence")
    both = [
        ref["ms"] / test["ms"]
        for ref, test in zip(records["native"], records["chosen"], strict=True)
    ]
    ratio = statistics.median(a) / statistics.median(b)
    worst = max(v["kl"] for v in accuracy)
    agree = statistics.mean(v["agreement"] for v in accuracy)
    peak_delta = max(r["live_peak_bytes"] for r in records["chosen"]) - max(
        r["live_peak_bytes"] for r in records["native"]
    )
    accepted = (
        ratio > 1.05
        and min(both) > 1.03
        and worst < 0.0005
        and agree >= 0.98
        and peak_delta <= 32 * 2**20
    )
    return dict(
        speedup=ratio,
        ratios=both,
        worst_kl=worst,
        agreement=agree,
        peak_delta_bytes=peak_delta,
        eligible=accepted,
    )


def time_calls(group, iterations, *, operation=None):
    stream = capture_stream()
    current = torch.cuda.current_stream()
    stream.wait_stream(current)

    def apply():
        for x, layer, depth, _ in group:
            if operation is None:
                y = project(
                    x,
                    layer.weight,
                    layer.codes[depth - 1],
                    layer.scales[depth - 1],
                    layer.group_size,
                )
            else:
                y = operation(x, layer, depth)
        return y

    with torch.cuda.stream(stream):
        for _ in range(3):
            apply()
    current.wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        last = apply()
    samples = []
    try:
        for _ in range(5):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(iterations):
                graph.replay()
            end.record()
            end.synchronize()
            samples.append(begin.elapsed_time(end) * 1000 / (iterations * len(group)))
        if not torch.isfinite(last).all():
            raise ValueError("Nonfinite projection output")
    finally:
        torch.cuda.synchronize()
        graph.reset()
    return samples


@torch.inference_mode()
def measure_shape(group, key, name):
    with selected({key: name}):
        errors = []
        for x, layer, depth, reference in group:
            actual = project(
                x, layer.weight, layer.codes[depth - 1], layer.scales[depth - 1], layer.group_size
            )
            errors.append(
                float((actual.float() - reference).norm() / reference.norm().clamp_min(1.0e-8))
            )
            if not math.isfinite(errors[-1]):
                raise ValueError("Invalid projection")
        valid = max(errors) <= 0.002
        if not valid and name != "native":
            return dict(valid=False, relative_l2=max(errors))
        times = time_calls(group, 12)
        return dict(
            valid=valid, relative_l2=max(errors), us=statistics.median(times), samples_us=times
        )


@torch.inference_mode()
def screen(engine, batch):
    engine.release_batch()
    model = engine.model
    shapes = defaultdict(list)
    rng = torch.Generator(device="cuda").manual_seed(7171 + batch)
    for layer in model.modules():
        if isinstance(layer, LoopLinear):
            rows, cols = layer.weight.shape
            key = batch, rows, cols, layer.group_size
            for depth in (1, 2):
                x = torch.randn(batch, 1, cols, dtype=torch.bfloat16, device="cuda", generator=rng)
                y = (
                    torch.nn.functional.linear(x.float(), layer.effective(depth).float())
                    .bfloat16()
                    .float()
                )
                shapes[key].append((x, layer, depth, y))
    if sum(map(len, shapes.values())) != 48:
        raise ValueError("Unverified model layout")
    plan = {}
    evidence = []
    for key, group in shapes.items():
        choices = ["legacy", *layouts(batch)]
        profile = {}
        profile["native_first"] = measure_shape(group, key, "native")
        for name in choices:
            if not permitted(*key, name):
                continue
            profile[name] = measure_shape(group, key, name)
        profile["native_last"] = measure_shape(group, key, "native")
        best = choose(profile)
        plan[key] = best
        bytes_temp = (
            0
            if best in ("native", "legacy")
            else scratch_bytes(batch, key[1], layouts(batch)[best])
        )
        evidence.append(
            dict(
                key=key, count=len(group), profile=profile, selected=best, scratch_bytes=bytes_temp
            )
        )
    return plan, evidence


@torch.inference_mode()
def assess(engine, batch, tokens, pad):
    sequence = [token for _, prompt in tokens for token in prompt]
    start = 512
    prompts_ = [sequence[start + i * 131 : start + i * 131 + 512] for i in range(batch)]
    targets = [sequence[start + i * 131 + 512 : start + i * 131 + 640] for i in range(batch)]
    if not all(len(x) == 128 for x in targets):
        raise ValueError("Insufficient independent inputs")
    fixed = torch.tensor(targets, device="cuda").T.contiguous().unsqueeze(-1)
    steps = list(fixed.unbind())
    plan, details = screen(engine, batch)
    result = dict(screen=details, eligible=False)
    if set(plan.values()) == {"native"}:
        result["reason"] = "no_measured_gain"
        return result
    readings = {"native": [], "chosen": []}
    accuracy = []
    try:
        with selected(plan):
            check = validate_projections(engine.model, batch)
            result["validation"] = check
            if check["fused_relative_l2"] > 0.002 or check["tested"] != 48:
                result["reason"] = "projection_error"
                return result
            for order in [("native", "chosen"), ("chosen", "native")]:
                logits = {}
                for name in order:
                    row, value = replay(engine, prompts_, steps, pad, name == "chosen", 5)
                    readings[name].append(row)
                    logits[name] = value.cpu()
                    del value
                for a, b in zip(logits["native"].split(8), logits["chosen"].split(8), strict=True):
                    accuracy.append(stats(a.cuda(), b.cuda()))
        result.update(end_gate(readings, accuracy), timings=readings, logits=accuracy)
    finally:
        engine.release_batch()
        configure(engine.model)
    return result


def main():
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    out = ROOT / "runs"
    folders = identities(cfg, ROOT.parent)
    if set(folders) != {"OCC", "Loop"} or cfg["batches"] != [1, 8, 32]:
        raise ValueError("Invalid timing study")
    model_path = Path((out / "model-path.txt").read_text().strip())
    source_identity(model_path, cfg)
    path = ROOT / "data/probe.jsonl"
    if (
        sha256(path) != cfg["probe_sha256"]
        or sha256(ROOT / "data/manifest.json") != cfg["manifest_sha256"]
        or sha256(model_path / "tokenizer.json") != cfg["tokenizer_sha256"]
    ):
        raise ValueError("Probe source changed")
    tasks = [json.loads(line) for line in path.read_text().splitlines()]
    verify_pairs(tasks, cfg["worlds"])
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    # Exclude all first-token contexts used for timing in the earlier pilot.
    encoded = prompts(tokenizer, tasks)[100:500]
    torch.manual_seed(cfg["seed"])
    atomic_json(out / "probe-config.json", cfg)
    engine = Engine(ROOT, group="Full", checkpoint=folders["Loop"])
    records = {}
    try:
        for step, batch in enumerate(cfg["batches"], 1):
            start = time.monotonic()
            r = assess(engine, batch, encoded, tokenizer.pad_token_id)
            records[str(batch)] = r
            atomic_json(out / "probe-partial.json", records)
            emit(
                "probe_progress",
                step=step,
                model=f"B{batch}",
                examples=48,
                elapsed=time.monotonic() - start,
                **{k: v for k, v in r.items() if type(v) in (float, bool, int)},
            )
    finally:
        engine.close()
        del engine
        gc.collect()
        torch.cuda.empty_cache()
    atomic_json(
        out / "probe-results.json",
        dict(
            batches=records,
            gpu=torch.cuda.get_device_name(),
            pytorch=str(torch.__version__),
            live_after=torch.cuda.memory_allocated(),
            checkpoint=cfg["models"]["Loop"]["training.pt"],
        ),
    )
    emit("probe_complete", step=len(records), examples=48, batches=len(records))


if __name__ == "__main__":
    tracking.start("partition-probe")
    try:
        main()
    finally:
        tracking.finish()
