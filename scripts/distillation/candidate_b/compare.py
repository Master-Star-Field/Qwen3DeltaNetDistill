"""Recalculate the paired comparisons locally, without a model or any online service."""

import argparse
from pathlib import Path

from occ_distill.candidate_b.artifacts import atomic
from occ_distill.candidate_b.metrics import N, compare
from occ_distill.candidate_b.protocol import WORKTREE, fingerprint, read, sha


def recalculate(run, panel, output, q4=None):
    """Read a completed immutable worker folder. Write only to a different directory."""
    run = run.resolve(strict=True)
    panel = panel.resolve(strict=True)
    output = output.resolve()
    if output.exists() or any(p in output.parents for p in (run, panel, WORKTREE)):
        raise ValueError("choose a fresh report file outside checkout, evaluation and run")
    if sha(run / "SHA256SUMS.json") != read(run / "COMPLETE")["sha256"]:
        raise ValueError("incomplete result bundle")
    checks = read(run / "SHA256SUMS.json")

    def verified(name):
        path = run / name
        if sha(path) != checks[name]:
            raise ValueError("result checksum mismatch")
        return read(path)

    if verified("binding.json")["panel"] != sha(panel / "panel.json"):
        raise ValueError("wrong benchmark release")
    lock = read(panel / "panel.json")
    if sha(panel / "panel.json") != (panel / "READY").read_text().strip():
        raise ValueError("invalid evaluation panel")
    for name in ("external.json", "baseline.json"):
        if sha(panel / name) != lock["files"][name]:
            raise ValueError("reference file mismatch")
    strict = read(q4) if q4 else None
    baseline = read(panel / "baseline.json")
    external = read(panel / "external.json")
    report = dict(
        policy=fingerprint(verified("exports/policy.json")),
        panel=sha(panel / "panel.json"),
        paired_source=sha(q4) if q4 else None,
    )
    for label in ("B-full", "B-auto"):
        prefix = "runs/evaluation/" + label + "/"
        if verified(prefix + "binding.json") != {"identity": report["policy"], "label": label}:
            raise ValueError("wrong policy for evaluation")
        rows = {k: verified(prefix + k + ".json")["records"] for k in N}
        report[label] = compare(rows, baseline, external["scores"], strict)
    atomic(output, report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--panel", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--q4", type=Path, help="Mapping of the 11 metrics to individual Q4 records")
    args = p.parse_args()
    result = recalculate(args.run, args.panel, args.output, args.q4)
    print({k: result[k]["quality"] for k in ("B-full", "B-auto")})
