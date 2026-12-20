"""Recompute the OCC-compact release tables locally, without importing ML libraries."""

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
from statistics import median

MODELS = {
    "OCC": "OCC",
    "Loop-57": "Loop GQA",
    "Loop-60": "DeltaLoop",
    "MLX-BF16": "MLX-BF16",
    "MLX-8": "MLX-8",
    "MLX-6": "MLX-6",
    "MLX-4": "MLX-4",
}
WORKLOADS = {(1, 512), (8, 4096), (1, 16384)}


def read_csv(folder: Path, digests: dict[str, str], name: str, *columns: str) -> dict:
    data = (folder / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digests.get(name):
        raise ValueError(f"{name}: SHA256 mismatch or missing checksum")
    rows = {}
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")):
        key = tuple(row[col] for col in columns)
        if key in rows or not all(key):
            raise ValueError(f"{name}: duplicate or empty key {key}")
        rows[key] = row
    return rows


def summary(folder: Path) -> str:
    """Compare matched questions and workloads only. All rates are relative to OCC."""
    digests = {}
    for line in (folder / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        checksum, name = line.split(maxsplit=1)
        if name in digests:
            raise ValueError(f"{name}: duplicate checksum")
        digests[name] = checksum
    weights = read_csv(folder, digests, "weights.csv", "model")
    speeds = read_csv(folder, digests, "inference.csv", "model", "batch", "length")
    scores = read_csv(folder, digests, "benchmarks.csv", "model", "task")
    tasks = [task for model, task in scores if model == "OCC"]
    if set(weights) != {(m,) for m in MODELS}:
        raise ValueError("Expected one weights row for every release model")
    if len(tasks) != 15 or set(scores) != {(m, t) for m in MODELS for t in tasks}:
        raise ValueError("Expected 15 matched benchmarks per model")
    if set(speeds) != {(m, str(b), str(n)) for m in MODELS for b, n in WORKLOADS}:
        raise ValueError("Expected three matched batch/length pairs per model")

    def relative(model: str, field: str) -> float:
        changes = []
        for batch, length in WORKLOADS:
            base, value = (
                float(speeds[variant, str(batch), str(length)][field]) for variant in ("OCC", model)
            )
            if not (0 < base < math.inf and 0 < value < math.inf):
                raise ValueError(f"{field}: expected finite positive measurements")
            changes.append(100 * (value / base - 1))
        return median(changes)

    lines = [
        "H100: median change vs OCC, 3 paired workloads (not the 12-workload grid).",
        "MLX weights were unpacked to BF16 before CUDA inference.",
        f"{'Model':<12} {'Text GiB':>10} {'Peak VRAM':>12} {'Tokens/s':>12} {'TTFT':>12}",
    ]
    for model, label in MODELS.items():
        size = int(weights[model,]["text_bytes"])
        if size <= 0:
            raise ValueError(f"{label}: expected positive text_bytes")
        changes = [relative(model, metric) for metric in ("peak_gib", "tps", "ttft_ms")]
        lines.append(
            f"{label:<12} {size / 2**30:>10.3f}" + "".join(f"{v:>+11.1f}%" for v in changes)
        )

    lines.extend(["", "Benchmark scores (%), compared on the same number of examples:"])
    lines.append(f"{'Task':<19} {'n':>6}" + "".join(f"{v:>11}" for v in MODELS.values()))
    for task in tasks:
        count = int(scores["OCC", task]["n"])
        values = []
        for model in MODELS:
            row = scores[model, task]
            score = float(row["score_pct"])
            if count <= 0 or int(row["n"]) != count or not 0 <= score <= 100:
                raise ValueError(f"{task}: mismatched sample size or invalid score")
            values.append(score)
        lines.append(f"{task:<19} {count:>6}" + "".join(f"{v:>11.2f}" for v in values))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Local OCC-compact/evaluation directory")
    args = parser.parse_args()
    try:
        print(summary(args.folder))
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
