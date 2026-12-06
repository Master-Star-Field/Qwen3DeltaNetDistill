"""Render measured accuracy by benchmark, preserving missing experiments."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from occ.evaluation.memory_experiment import TASKS
from occ.models.gated_delta import VARIANTS


def render_table(benchmarks, scores, counts):
    headings = ["Модель", "Параметры", *(label for label, *_ in benchmarks)]
    print("| " + " | ".join(headings) + " |")
    print("| " + " | ".join(["---"] * len(headings)) + " |")
    for variant in VARIANTS:
        cells = [variant, ", ".join(f"{n:,}" for n in sorted(counts[variant])) or "—"]
        for _, task, size, changes in benchmarks:
            values = list(scores[variant, task, size, changes].values())
            if not values:
                cells.append("—")
                continue
            deviation = f" ± {100 * stdev(values):.2f}" if len(values) > 1 else ""
            cells.append(f"{100 * mean(values):.2f}{deviation} ({len(values)})")
        print("| " + " | ".join(cells) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path)
    args = parser.parse_args()
    scores = defaultdict(dict)
    counts = defaultdict(set)
    for path in args.metrics:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            variant = row["variant"]
            key = (variant, row["task"], row["size"], row["changes"])
            seed = row["seed"]
            value = row["hits"] / row["total"]
            if seed in scores[key] and scores[key][seed] != value:
                raise ValueError(f"Conflicting duplicate result: {key}, seed {seed}")
            scores[key][seed] = value
            counts[variant].add(row["params"])
    groups = {
        "Ассоциативный поиск и композиция": ("mqar", "overwrite", "graph"),
        "Состояние после обменов": ("swaps",),
    }
    print("# Сравнение Gated DeltaNet\n")
    print("Средняя точность в процентах ± выборочное SD. В скобках число seed.\n")
    for title, tasks in groups.items():
        print(f"## {title}\n")
        benchmarks = [(f"{task} {n}/{k}", task, n, k) for task in tasks for n, k in TASKS[task][2]]
        render_table(benchmarks, scores, counts)
        print()
    print("## Поиск фактов в тексте\n")
    render_table(
        [("SQuAD support@1", "squad", None, None), ("HotpotQA both@2", "hotpot", None, None)],
        scores,
        counts,
    )


if __name__ == "__main__":
    main()
