"""Offline paired B+ vs B. Read two completed experiment folders, write outside both."""

import argparse
import math
from pathlib import Path

from occ_distill.candidate_b.artifacts import atomic
from occ_distill.candidate_b.metrics import N, checked, prompts
from occ_distill.candidate_b.protocol import WORKTREE, fingerprint, read, sha
from occ_distill.candidate_b.study import extended
from occ_distill.evaluation.matrix_table import pair


class Results:
    def __init__(self, path):
        self.root = path.resolve(strict=True)
        index = self.root / "SHA256SUMS.json"
        if sha(index) != read(self.root / "COMPLETE")["sha256"]:
            raise ValueError("not a sealed run")
        self.hashes = read(index)
        self.binding = self.load("binding.json")
        self.config = self.binding["config"]
        self.policy = self.load("exports/policy.json")
        self.independent = self.load("runs/independent.json")
        if self.policy["student"]["identity"] != self.binding["identity"] or self.independent[
            "binding"
        ] != fingerprint(self.policy):
            raise ValueError("policy or independent split mismatch")

    def load(self, name):
        f = self.root / name
        if (
            self.root not in f.parents
            or f.resolve(strict=True) != f
            or self.hashes.get(name) != sha(f)
        ):
            raise ValueError("unverified study artifact")
        return read(f)

    def panel(self, label):
        prefix = f"runs/evaluation/{label}/"
        marker = self.load(prefix + "binding.json")
        if marker != {"label": label, "identity": fingerprint(self.policy)}:
            raise ValueError("wrong benchmark identity")
        return {k: self.load(prefix + k + ".json")["records"] for k in N}


def paired_question_scores(a, b, name):
    need_digest = name != "BrowseComp-Plus"
    if prompts(a, need_digest) != prompts(b, need_digest):
        raise ValueError("prompt digest mismatch")
    ctrl, new = checked(name, a), checked(name, b)
    stats = pair(ctrl, new)
    stats.update(
        control_pct=100 * sum(v[0] for v in ctrl.values()) / len(ctrl),
        improved=[i for i in sorted(ctrl) if new[i][0] - ctrl[i][0] > 1e-8],
        degraded=[i for i in sorted(ctrl) if ctrl[i][0] - new[i][0] > 1e-8],
    )
    return stats


def timing(a, b):
    def by_shape(data):
        if data["materialized_dtype"] != "bf16" or data["loading_excluded"] is not True:
            raise ValueError("unmatched measurement convention")
        rows = data["measurements"]
        group = {(r["batch"], r["length"], r["new_tokens"]): r for r in rows}
        if len(group) != len(rows) or set(group) != {
            (1, 512, 256),
            (8, 4096, 256),
            (1, 16384, 256),
        }:
            raise ValueError("wrong timing grid")
        return group

    x, y = by_shape(a), by_shape(b)
    out = []
    for k, r in x.items():
        v = y[k]
        if r["prompt_digest"] != v["prompt_digest"] or not all(
            math.isfinite(s[f]) and s[f] > 0
            for s in (r, v)
            for f in ("tokens_per_second", "peak_allocated")
        ):
            raise ValueError("unpaired timings")
        out.append(
            dict(
                batch=k[0],
                length=k[1],
                new_tokens=k[2],
                control_tps=r["tokens_per_second"],
                trial_tps=v["tokens_per_second"],
                ratio=v["tokens_per_second"] / r["tokens_per_second"],
                control_peak_bytes=r["peak_allocated"],
                trial_peak_bytes=v["peak_allocated"],
            )
        )
    return out


def paired_study(control, trial, output):
    output = output.resolve()
    if output.exists() or any(
        p in output.parents for p in (control.resolve(), trial.resolve(), WORKTREE)
    ):
        raise ValueError("choose a new file outside both runs and Git")
    a, b = Results(control), Results(trial)
    if a.binding["panel"] != b.binding["panel"] or b.config.get("candidate") != "B+":
        raise ValueError("different panel or wrong trial")
    expected, recipe = extended(a.config, b.config["study"])
    if a.config != expected or b.config != recipe:
        raise ValueError("different corpus, optimizer, or base configuration")
    out = dict(
        panel=a.binding["panel"],
        control=a.config["name"],
        trial=b.config["name"],
        size=[r.policy["bytes"] for r in (a, b)],
        independent=[r.independent["selected"] for r in (a, b)],
        timing_basis="Materialized BF16, loading excluded. Check worker hardware for parity.",
        variants={},
    )
    for mode in ("B-full", "B-auto"):
        x, y = a.panel(mode), b.panel(mode)
        out["variants"][mode] = dict(
            metrics={k: paired_question_scores(x[k], y[k], k) for k in N},
            timing=timing(*(r.load(f"runs/timing/{mode}.json") for r in (a, b))),
        )
    atomic(output, out)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "trial", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    report = paired_study(args.control, args.trial, args.output)
    print({k: len(v["metrics"]) for k, v in report["variants"].items()})
