"""Build per-benchmark OCC comparisons from completed, paired evaluation runs."""

import argparse
import json
from pathlib import Path

STAGES = {
    "assembled": "A · Assembled",
    "sequential": "B · Sequential",
    "pairwise": "C · Pairwise",
    "global": "D · Progressive + Global KL",
    "direct-global": "E · Global KL only",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--without-direct", action="store_true")
    args = parser.parse_args()
    stages = {
        folder: label
        for folder, label in STAGES.items()
        if folder != "direct-global" or not args.without_direct
    }
    scores = {}
    baseline = {}
    for folder, label in stages.items():
        path = args.root / "evaluations" / folder / "runs/evaluation/summary.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if len(data["rows"]) != 14:
            raise ValueError(f"Incomplete stage: {folder}")
        for row in data["rows"]:
            suite = row["suite"]
            if row["model"] == "OCC":
                previous = baseline.setdefault(suite, row)
                if previous["score"] != row["score"] or previous["count"] != row["count"]:
                    raise ValueError(f"OCC reference changed: {folder}/{suite}")
            elif row["model"] == "Full":
                scores.setdefault(suite, {})[label] = row
            else:
                raise ValueError(f"Unexpected model: {row['model']}")
    if len(scores) != 7:
        raise ValueError("Expected seven benchmark tables")
    lines = [
        "# OCC-4B · Full-corpus distillation and ablations",
        "",
        "Changes use the paired OCC baseline from the same benchmark protocol.",
        "",
    ]
    for suite, variants in sorted(scores.items()):
        if len(variants) != len(stages):
            raise ValueError(f"Incomplete comparison for {suite}")
        rows = {"OCC": baseline[suite], **variants}
        lines.extend(
            [
                f"## {suite} — {baseline[suite]['count']} items per model",
                "",
                "| Model | Raw score (%) | IRT++ (%) | Change (pp) | 95% interval (pp) |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for label, row in rows.items():
            score = 100 * row["score"]
            irt = row["irt_plus_plus"]
            delta = 100 * row["delta"]
            ci = row.get("paired_delta_ci95")
            irt_text = "—" if irt is None else f"{100 * irt:.2f}"
            interval = "—" if ci is None else f"{100 * ci[0]:+.2f} … {100 * ci[1]:+.2f}"
            lines.append(f"| {label} | {score:.2f} | {irt_text} | {delta:+.2f} | {interval} |")
        lines.append("")
    output = args.root / "benchmark-comparison.md"
    temporary = output.with_suffix(".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(output)


if __name__ == "__main__":
    main()
