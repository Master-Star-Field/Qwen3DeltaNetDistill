"""Isolate the rank/storage frontier of cross-layer dictionaries at step zero."""

import gc
import time
import argparse
from pathlib import Path
from statistics import mean

import torch

from occ_distill.models import shared_basis as basis
from occ_distill.runtime import tracking
from occ_distill.training import rank_probe as probe
from occ_distill.training import group_probe as base
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.training.network import teacher_cache

PLAN = dict(ranks=basis.RANKS, seed=8031, prefix=512, dev=19, bound=2772477952)


@torch.no_grad()
def run(cfg):
    if cfg["basis_study"] != PLAN:
        raise ValueError("Unexpected shared-rank plan")
    teacher, sample, clean, plan = probe.prepare(cfg)
    dev = teacher_cache(teacher, clean, 512, global_only=True)
    train = teacher_cache(teacher, sample, 512, global_only=True)
    report = dict(
        gpu=torch.cuda.get_device_name(),
        record_ids=[r["record_id"] for r in clean],
        sample=plan,
        results={},
        dev_tokens=sum(len(row["ids"]) for row in clean),
    )
    for step, (mode, r) in enumerate(basis.RANKS.items(), start=1):
        start = time.monotonic()
        model, errors = basis.build(teacher, mode, r, PLAN["seed"])
        model.eval().requires_grad_(False)
        sizes = basis.budget(mode, r)
        train_res = probe.score(teacher, model, train, cfg)
        dev_res = probe.score(teacher, model, dev, cfg)
        error = mean(x for values in errors.values() for x in values)
        emit("recall_dev", step=step, model=mode, weight_nmse=error, **sizes, **dev_res["scores"])
        report["results"][mode] = dict(
            **dev_res,
            train=train_res,
            errors=errors,
            weight_nmse=error,
            seconds=time.monotonic() - start,
            **sizes,
        )
        atomic_json(ROOT / "runs/probe-results.json", report)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    emit("probe_complete", step=len(basis.RANKS), models=len(basis.RANKS), examples=len(clean))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    args = parser.parse_args()
    tracking.start("basis-study")
    try:
        run(base.read(args.profile))
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
