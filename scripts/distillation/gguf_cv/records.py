"""Attach verified internal probe results to the project, one benchmark per task."""

import argparse
import json
from pathlib import Path
from statistics import mean

from tracking import PROTOCOL, monitor, verify


def benchmark(name, title, metric, value, step, unit, direction, split, samples):
    monitor(
        "benchmark",
        name,
        title,
        metric,
        value,
        "--step",
        step,
        "--unit",
        unit,
        "--direction",
        direction,
        "--split",
        split,
        "--samples",
        samples,
    )


def ablation(name, control, variant, metric, value, baseline, step, unit, direction):
    monitor(
        "ablation",
        name,
        control,
        variant,
        metric,
        value,
        "--baseline",
        baseline,
        "--unit",
        unit,
        "--direction",
        direction,
        "--step",
        step,
    )


def record(data, i, spectr_id=None):
    root = data / f"annenkov_cv_{i}"
    verify(root)
    info = json.loads((root / "receipt.json").read_bytes())
    params = info["params"]
    name = spectr_id or info["name"]
    if name != info["name"]:
        entry = next(r for r in monitor("snapshot")["runs"] if r["id"] == name)
        if (
            entry["name"] != info["name"]
            or entry["comet_url"] != info["url"]
            or entry["node_id"] != info["host"]
        ):
            raise ValueError("unmatched scheduler attempt")
    stats = json.loads((root / "results.json").read_bytes())
    variant = params["variant"]
    if variant == "tensor_replay":
        monitor(
            "benchmark",
            name,
            "GGML block replay",
            "exact_blocks",
            stats["stats"]["replay_block_match_pct"],
            "--step",
            params["tensors"],
            "--unit",
            "%",
            "--direction",
            "max",
            "--split",
            "all tensors",
        )
    elif variant == "Loop60-precision":
        from compare import transfer

        loop = transfer(data)["arms"]
        for tag, arm in loop.items():
            for key, unit in (("kl", "nat"), ("ce", "nat")):
                benchmark(
                    name, "Loop-60 / " + tag, key, arm["overall"][key], 30, unit, "min", "dev", 30
                )
                if tag not in ("release", "Ref60"):
                    ablation(
                        name,
                        "Loop-60 / release",
                        tag,
                        key,
                        arm["overall"][key],
                        loop["release"]["overall"][key],
                        30,
                        unit,
                        "min",
                    )
    else:
        control = data / ("annenkov_cv_1" if i in (1, 3) else "annenkov_cv_5")
        verify(control, full=False)
        ctrl = json.loads((control / "receipt.json").read_bytes())
        if ctrl["host"] != info["host"] or ctrl["params"]["panel_sha256"] != params["panel_sha256"]:
            raise ValueError("unmatched backend or data")
        for split, rec in stats.items():
            raw = [
                json.loads(line) for line in (root / (split + ".jsonl")).read_text().splitlines()
            ]
            base = [
                json.loads(line) for line in (control / (split + ".jsonl")).read_text().splitlines()
            ]
            if [(r["uid"], r["gold"]) for r in raw] != [(r["uid"], r["gold"]) for r in base]:
                raise ValueError("incompatible panel")
            step = raw[-1]["step"]
            if split == "holdout" or "holdout" not in stats:
                for k, v in rec["by_task"].items():
                    rows = [r for r in raw if r["task"] == k]
                    score = 100 * mean(r["pred"] == r["gold"] for r in rows)
                    if abs(score - v["accuracy"]) > 1e-8:
                        raise ValueError("wrong split score")
                    monitor(
                        "benchmark",
                        name,
                        "OCC choice / " + k,
                        "accuracy",
                        score,
                        "--step",
                        step,
                        "--split",
                        "internal " + split,
                        "--unit",
                        "%",
                        "--direction",
                        "max",
                        "--samples",
                        len(rows),
                    )
            if variant not in ("release", "teacher"):
                monitor(
                    "ablation",
                    name,
                    "Q4_K_M / " + split,
                    variant,
                    "choice accuracy",
                    rec["overall"]["accuracy"],
                    "--baseline",
                    100 * mean(r["pred"] == r["gold"] for r in base),
                    "--unit",
                    "%",
                    "--direction",
                    "max",
                    "--step",
                    step,
                )
            if "kl" in rec["overall"]:
                value = rec["overall"]["kl"]
                benchmark(
                    name,
                    "OCC four prefixes",
                    "KL to BF16",
                    value,
                    step,
                    "nat",
                    "min",
                    "internal " + split,
                    len(raw),
                )
                if variant not in ("teacher", "release"):
                    ablation(
                        name,
                        "Q4_K_M (cv_5) / " + split,
                        variant,
                        "KL to BF16",
                        value,
                        mean(r["kl"] for r in base),
                        step,
                        "nat",
                        "min",
                    )
            if "identical_pct" in rec["overall"]:
                benchmark(
                    name,
                    "OCC text-only",
                    "identical logits",
                    rec["overall"]["identical_pct"],
                    step,
                    "%",
                    "max",
                    "internal " + split,
                    len(raw),
                )
    print("recorded", name, variant, flush=True)
    monitor("review", "--session", PROTOCOL["session"], "--now")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("ids", type=int, nargs="+")
    a = p.parse_args()
    for i in a.ids:
        record(a.data, i)
