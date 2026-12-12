"""Verify the frozen choice, test prompts, paired raw scores and inference workloads."""

import argparse
import json
import math
from pathlib import Path

from wrr_quality_gate import evaluate

from occ_distill.data.holdout_guard import verify_benchmark, verify_inputs
from occ_distill.models.loop_delta import ARCHITECTURE
from occ_distill.runtime.io import atomic_json, sha256
from occ_distill.training.loop_recovery import verify_evaluation_files


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint(root):
    decision = read(root / "runs/loop-decision.json")
    step = decision["selected_step"]
    if step <= 0 or decision["checkpoint"] != f"candidate-{step}":
        raise ValueError("Missing or untrained candidate")
    path = root / "checkpoints" / decision["checkpoint"]
    if (
        not (path / "READY").is_file()
        or sha256(path / "training.pt") != decision["training_sha256"]
        or sha256(path / "channel-selection.json") != decision["selection_sha256"]
    ):
        raise ValueError("The chosen checkpoint changed before testing")
    spec = read(path / "channel-selection.json")
    groups = spec["active_groups"]
    if spec["architecture"] != ARCHITECTURE or len(set(groups)) < 4:
        raise ValueError("Insufficient number of loop replacements")
    if spec["schedules"] != decision["schedules"] or any(
        len(spec["schedules"][str(g)]) not in (2, 3) for g in groups
    ):
        raise ValueError("Missing loop passes")
    return path, decision


def verify_latency(data, batches, *, historical=False):
    metrics = (
        "ttft_p50_ms",
        "itl_p50_ms",
        "decode_tokens_per_second",
        "scenario_peak_allocated_bytes",
    )
    rows = data["rows"]
    lookup = {(r["model"], r["batch"], r["prompt_tokens"]): r for r in rows}
    keys = [(b, length) for b in batches for length in (512, 4096, 16384, 32768)]
    if len(lookup) != len(rows):
        raise ValueError("Duplicate latency results")
    if len(lookup) != len(keys) * 2:
        raise ValueError("Incomplete latency matrix")
    memory = data["model_memory"]
    for name in ("OCC", "Full"):
        if memory[name]["live_before_load_bytes"] > 64 * 2**20:
            raise ValueError("Model was loaded over an existing live allocation")
        if memory[name]["gpu"] != memory["OCC"]["gpu"]:
            raise ValueError("GPU differs between paired measurements")
    for batch, length in keys:
        left, right = (lookup[(name, batch, length)] for name in ("OCC", "Full"))
        if left["prompt_sha256"] != right["prompt_sha256"]:
            raise ValueError("Latency workloads differ")
        for row in (left, right):
            if (
                row["generated_tokens_per_request"] != 256
                or row["repetitions"] != data["protocol"]["ttft_repetitions"]
                or not row["finite_final_logits"]
                or not all(math.isfinite(row[k]) and row[k] > 0 for k in metrics)
            ):
                raise ValueError("Invalid latency measurement")
    stable = data["stability"]
    if len(stable) != 4 or {(r["model"], r["prompt_tokens"]) for r in stable} != {
        (name, length) for name in ("OCC", "Full") for length in (4096, 32768)
    }:
        raise ValueError("Missing long-generation controls")
    if any(
        not r["finite_final_logits"] or r["generated_tokens_per_request"] != 2048 for r in stable
    ):
        raise ValueError("Invalid stability run")
    if historical:
        return
    if data["protocol"].get("scenario_isolation") != "release_batch_before_peak_reset_v2":
        raise ValueError("Missing scenario isolation")
    for row in [*rows, *stable]:
        peak = max(
            row[k]
            for k in (
                "warmup_prefill_peak_bytes",
                "capture_peak_bytes",
                "warmup_decode_peak_bytes",
                "peak_allocated_bytes",
            )
        )
        if (
            row.get("batch_released_before_reset") is not True
            or row["graph_already_captured"] is not False
            or row["live_before_prefill_bytes"] >= row["warmup_prefill_peak_bytes"]
            or row["scenario_peak_allocated_bytes"] != peak
        ):
            raise ValueError("Stale batch or inconsistent peak memory")
        if (
            row["prompt_sha256"]
            != lookup[("OCC", row["batch"], row["prompt_tokens"])]["prompt_sha256"]
        ):
            raise ValueError("Stability workloads differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stage", choices=("checkpoint", "quality", "latency"), required=True)
    parser.add_argument("--batches", default="1,8,32")
    args = parser.parse_args()
    root = args.root
    path, decision = checkpoint(root)
    if args.stage == "checkpoint":
        print(path)
        return
    evaluation = root / "runs/evaluation"
    config = read(root / "runs/loop-profile.json")["profile"]
    verify_evaluation_files(config)
    model = Path((root / "runs/model-path.txt").read_text().strip())
    manifest = verify_inputs(
        root / "data", root / "data/evaluation", model / "tokenizer.json", config["manifest_sha256"]
    )
    provenance = read(evaluation / "provenance.json")["identity"]
    if (
        decision["training_sha256"] != provenance["checkpoint_sha256"]
        or decision["selection_sha256"] != provenance["architecture_sha256"]
        or provenance["prepared_sha256"] != sha256(root / "data/evaluation/prepared.json")
    ):
        raise ValueError("Benchmark provenance differs from the preselected weights or inputs")
    for name in ("OCC", "Full"):
        verify_benchmark(evaluation / name, manifest["holdout"])
        rows = read(evaluation / name / "RULER.json")["records"]
        if any(len(row.get("prompt_sha256", "")) != 64 for row in rows):
            raise ValueError("Missing rendered RULER input identity")
    scores = evaluate(evaluation)
    for row in scores:
        row["student"] = row.pop("wrr")
    summary = {
        "selected_step": decision["selected_step"],
        "checkpoint_sha256": decision["training_sha256"],
        "passed": all(row["passed"] for row in scores),
        "rows": scores,
    }
    atomic_json(root / "runs/loop-quality.json", summary)
    print(json.dumps(summary, indent=2))
    if args.stage == "latency":
        batches = [int(x) for x in args.batches.split(",")]
        verify_latency(read(evaluation / "latency.json"), batches)
        print("Paired inference matrix and 2048-token stability checks verified")


if __name__ == "__main__":
    main()
