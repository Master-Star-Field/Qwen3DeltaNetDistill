"""Offline release report tests using synthetic, deliberately unbalanced measurements."""

import csv
import runpy
import hashlib
from pathlib import Path

import pytest

tool = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts/distillation/release_metrics.py")
)
summary = tool["summary"]


def release(root, edit=None):
    weights = [["model", "text_bytes"]]
    speeds = [["model", "batch", "length", "peak_gib", "tps", "ttft_ms"]]
    scores = [["model", "task", "n", "score_pct"]]
    for model in tool["MODELS"]:
        weights.append([model, 2**30])
        for i, (batch, length) in enumerate(sorted(tool["WORKLOADS"])):
            speed = (10, 500, 300)[i] if model == "OCC" else (500, 400, 330)[i]
            speeds.append([model, batch, length, 1, speed, 8])
        scores.extend([[model, f"task{i}", 20, 45] for i in range(15)])
    if edit:
        edit(weights, speeds, scores)

    manifest = []
    for name, rows in (("weights", weights), ("inference", speeds), ("benchmarks", scores)):
        path = root / (name + ".csv")
        with path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        manifest.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}")
    (root / "SHA256SUMS").write_text("\n".join(manifest), encoding="utf-8")


def test_median_of_paired_changes(tmp_path):
    release(tmp_path)
    lines = summary(tmp_path).splitlines()
    # The median of (+4900%, -20%, +10%) is +10%, unlike the ratio of medians.
    assert next(row for row in lines if row.startswith("DeltaLoop")).split()[1:] == [
        "1.000",
        "+0.0%",
        "+10.0%",
        "+0.0%",
    ]
    assert sum(line.startswith("task") for line in lines) == 15


def test_reject_modified_csv(tmp_path):
    release(tmp_path)
    (tmp_path / "weights.csv").write_bytes(b"edited")
    with pytest.raises(ValueError, match="SHA256"):
        summary(tmp_path)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda w, s, q: w.append(w[-1]), "duplicate"),
        (lambda w, s, q: s.pop(), "matched batch"),
        (lambda w, s, q: s[-1].__setitem__(1, 32), "matched batch"),
        (lambda w, s, q: s[-1].__setitem__(-1, "nan"), "finite positive"),
        (lambda w, s, q: q.pop(), "15 matched"),
        (lambda w, s, q: q[-1].__setitem__(2, 10), "sample size"),
        (lambda w, s, q: q[-1].__setitem__(3, 110), "invalid score"),
    ],
)
def test_incompatible_or_incomplete_panels(tmp_path, edit, message):
    release(tmp_path, edit)
    with pytest.raises(ValueError, match=message):
        summary(tmp_path)
