import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path

BENCHMARKS = {
    "RULER": 120,
    "tinyArc": 100,
    "tinyGSM8k": 100,
    "tinyHellaswag": 100,
    "tinyMMLU": 100,
    "tinyTruthfulQA": 100,
    "tinyWinogrande": 100,
}


def load_scores(folder, suite, model, expected_count):
    result = json.loads((folder / model / f"{suite}.json").read_text(encoding="utf-8"))
    rows = result["records"]
    if result["model"] != model or result["suite"] != suite or len(rows) != expected_count:
        raise ValueError(f"Unexpected result identity or count: {model}/{suite}")
    ids = []
    for row in rows:
        details = row.get("details", {})
        ids.append(
            (
                row["id"],
                details.get("doc_hash"),
                details.get("prompt_hash"),
                details.get("target_hash"),
                row.get("task"),
                row.get("context_length"),
                tuple(row.get("targets", [])),
                row.get("prompt_sha256"),
            )
        )
    score = sum(row["score"] for row in rows) / len(rows)
    # MC2 is a sum of normalized probabilities. Its float64 sum can exceed 1 by one ulp.
    if any(not -1e-12 <= row["score"] <= 1 + 1e-12 for row in rows):
        raise ValueError(f"Invalid per-item scores: {model}/{suite}")
    if len({row[0] for row in ids}) != len(ids) or not math.isclose(
        score, result["score"], abs_tol=1e-8
    ):
        raise ValueError(f"Inconsistent per-item scores or duplicate identities: {model}/{suite}")
    return ids, result["score"], [row["score"] for row in rows]


def paired_interval(ids, changes, *, clustered):
    # RULER repeats each task/example across context lengths; keep those measurements together.
    units = defaultdict(dict)
    for position, (identity, change) in enumerate(zip(ids, changes, strict=True)):
        if clustered:
            label, _, index = str(identity[0]).rsplit("-", 2)
            if label != identity[4]:
                raise ValueError(f"Unexpected RULER example ID: {identity[0]}")
        else:
            label, index = "all", position
        units[label].setdefault(index, []).append(change)
    strata = [[(sum(values), len(values)) for values in group.values()] for group in units.values()]
    rng = random.Random(2926)
    boot = []
    for _ in range(10_000):
        total, count = 0.0, 0
        for group in strata:
            for value, size in rng.choices(group, k=len(group)):
                total += value
                count += size
        boot.append(total / count)
    boot.sort()
    return boot[249], boot[9749]


def evaluate(folder, *, reference="OCC", student="Full"):
    result = []
    for suite, count in BENCHMARKS.items():
        base_ids, baseline, base_scores = load_scores(folder, suite, reference, count)
        student_ids, score, student_scores = load_scores(folder, suite, student, count)
        if student_ids != base_ids:
            raise ValueError(f"Baseline and student used different episodes: {suite}")
        delta = 100 * (score - baseline)
        clustered = suite == "RULER"
        ci = paired_interval(
            base_ids,
            [100 * (b - a) for a, b in zip(base_scores, student_scores, strict=True)],
            clustered=clustered,
        )
        result.append(
            dict(
                benchmark=suite,
                count=count,
                occ=100 * baseline,
                wrr=100 * score,
                delta_pp=delta,
                passed=delta >= -10 - 1e-9,
                paired_ci95_pp=ci,
                paired_unit="task/example across lengths" if clustered else "example",
                ci_above_floor=ci[0] >= -10 - 1e-9,
            )
        )
    return result


def contrasts(folder, labels):
    if labels == ["OCC", "Init", "Loop", "RLL"]:
        contrasts = [("Init", "Loop"), ("Loop", "RLL")]
    elif labels == ["OCC", "Four", "Init", "Loop", "Repeat"]:
        contrasts = [("Four", "Init"), ("Four", "Loop"), ("Init", "Loop"), ("Repeat", "Loop")]
    elif labels == ["OCC", "Loop", "Tuned", "Packed"]:
        contrasts = [("Loop", "Packed"), ("Tuned", "Packed")]
    elif labels == ["OCC", "Direct", "Common", "Init", "Loop", "Packed"]:
        contrasts = [
            ("Direct", "Common"),
            ("Common", "Init"),
            ("Init", "Packed"),
            ("Loop", "Packed"),
            ("Direct", "Packed"),
            ("Common", "Packed"),
        ]
    elif labels == ["OCC", "Loop", "KV8"]:
        contrasts = [("Loop", "KV8")]
    elif labels == ["OCC", "Loop", "RLL", "RLU", "RLM"]:
        contrasts = [("Loop", label) for label in labels[2:]] + [
            ("RLL", "RLU"),
            ("RLL", "RLM"),
            ("RLU", "RLM"),
        ]
    elif labels in [["OCC", "Loop", "Packed"], ["OCC", "Loop", "Packed", "RLP"]]:
        contrasts = [("Loop", name) for name in labels[2:]]
    elif labels == ["OCC", "W454", "RLW", "Warm", "Post"]:
        contrasts = [("W454", "RLW"), ("W454", "Warm"), ("Warm", "Post"), ("RLW", "Post")]
    else:
        raise ValueError("Unexpected transfer study")
    results = {}
    for left, right in [("OCC", v) for v in labels[1:]] + contrasts:
        rows = evaluate(folder, reference=left, student=right)
        for row in rows:
            row["base"] = row.pop("occ")
            row["student"] = row.pop("wrr")
            if left != "OCC":
                del row["passed"], row["ci_above_floor"]
        results[left + "-" + right] = rows
    return results


def main():
    parser = argparse.ArgumentParser(description="Check the per-benchmark OCC quality gate.")
    parser.add_argument("folder", type=Path, help="Paired runs/evaluation directory")
    parser.add_argument("--paired-profile", type=Path)
    args = parser.parse_args()
    if args.paired_profile:
        from occ_distill.runtime.io import atomic_json

        cfg = json.loads(args.paired_profile.read_text())
        report = contrasts(args.folder, list(cfg["models"]))
        atomic_json(args.folder.parent / "probe-contrasts.json", report)
        print("Verified", len(report), "paired comparisons with matched inputs.")
        return
    rows = evaluate(args.folder)
    passed = all(row["passed"] for row in rows)
    print(json.dumps({"passed": passed, "rows": rows}, indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
