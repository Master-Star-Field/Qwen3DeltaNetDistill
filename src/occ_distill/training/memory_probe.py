"""Intervention on recurring GatedDeltaNet writes. Offline quality; no timing claim."""

import argparse
from pathlib import Path

import torch

from occ_distill.models import shared_history as memory
from occ_distill.runtime import tracking
from occ_distill.training import rank_probe as probe
from occ_distill.training import group_probe as base
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.training.network import teacher_cache

PLAN = dict(
    seed=8223,
    counts=[1, 4],
    modes=list(memory.KINDS),
    ridge=0.01,
    rank=64,
    dev_prefix=512,
    visits=[1, 2],
    min_free_gib=12,
    kl_margin=0.02,
    ce_margin=0.01,
)


def validate(cfg):
    origin = cfg["subset_probe"]["sources"]["all"]
    if (
        cfg["history"] != PLAN
        or cfg["active_groups"] != list(range(8))
        or origin["training.pt"]
        != "5e79f84c1cf526f2e80cc98f22e0c58c491a847090de390448bb85257c5817cb"
        or cfg["chunk_tokens"] != 512
        or cfg["logit_tile"] != 64
    ):
        raise ValueError("Unpinned memory sharing probe")


@torch.no_grad()
def run(cfg):
    validate(cfg)
    teacher, sample, clean, plan = probe.prepare(cfg)
    groups = base.restore(teacher, base.resolve_source(cfg, "all"))
    dev = teacher_cache(teacher, clean, 512, global_only=True)
    train = teacher_cache(teacher, sample, 512, global_only=True)
    out = ROOT / "runs/probe-results.json"
    baseline = probe.score(teacher, groups, dev, cfg)
    parity = probe.score(teacher, memory.alter(groups, "parity"), dev, cfg)
    error = max(
        abs(a[k] - b[k])
        for a, b in zip(baseline["rows"], parity["rows"], strict=True)
        for k in ("kl", "ce", "hidden_nmse")
    )
    if error > 1e-4:
        raise ValueError(f"Unchanged scanner failed parity: {error}")
    emit("recall_dev", step=1, model="full", parity=error, **baseline["scores"])
    data = dict(
        gpu=torch.cuda.get_device_name(),
        record_ids=[r["record_id"] for r in clean],
        sample=plan,
        parity=error,
        results={"full": baseline},
        maps={},
        dev_tokens=sum(len(row["ids"]) for row in clean),
    )
    calibrate = memory.Calibrate()
    probe.score(teacher, memory.alter(groups, "calibrate", calibrate=calibrate), train, cfg)
    if len(calibrate.cross) != 16 or len(calibrate.gxx) != 8:
        raise ValueError("Did not observe all depth pairs")
    step = 1
    for count in PLAN["counts"]:
        maps = calibrate.compile(groups, count, PLAN["rank"], PLAN["ridge"], PLAN["seed"])
        data["maps"][count] = {
            key: {
                "index": (m["index"][::256] // 256).tolist(),
                "random": (m["random"][::256] // 256).tolist(),
                "scores": m["scores"].tolist(),
            }
            for key, m in maps.items()
        }
        for kind in PLAN["modes"]:
            name = f"{kind}-{count}"
            step += 1
            item = probe.score(teacher, memory.alter(groups, kind, maps), dev, cfg)
            sizes = memory.budget(kind, count, PLAN["rank"])
            data["results"][name] = dict(**item, **sizes)
            emit("recall_dev", step=step, model=name, **sizes, **item["scores"])
            atomic_json(out, data)
    if step != 13:
        raise ValueError("Missing intervention")
    emit("probe_complete", step=step, models=step, examples=len(dev))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    args = parser.parse_args()
    tracking.start("memory-probe")
    try:
        run(base.read(args.profile))
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
