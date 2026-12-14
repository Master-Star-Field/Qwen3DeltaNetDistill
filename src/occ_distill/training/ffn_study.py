"""Cohort of matched no-gradient interventions on the frozen recurrent #26."""

import argparse
import functools
import contextlib
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.training import rank_probe as probe
from occ_distill.training import group_probe as base
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.training.network import teacher_cache

WIDTHS = (64, 256, 512, 1024, 2048)
METHODS = ("random", "weight", "act", "joint", "gain")
PLAN = dict(seed=8301, counts=list(WIDTHS), methods=list(METHODS), visits=[0, 1, 2], single=512)


def common(cfg, arm, plan):
    origin = cfg["subset_probe"]["sources"]["all"]
    if (
        cfg[arm] != plan
        or cfg["active_groups"] != list(range(8))
        or origin["training.pt"]
        != "5e79f84c1cf526f2e80cc98f22e0c58c491a847090de390448bb85257c5817cb"
        or cfg["chunk_tokens"] != 512
        or cfg["logit_tile"] != 64
    ):
        raise ValueError("Invalid source or protocol")
    teacher, sample, clean, info = probe.prepare(cfg)
    parent = base.restore(teacher, base.resolve_source(cfg, "all"))
    dev = teacher_cache(teacher, clean, 512, global_only=True)
    train = teacher_cache(teacher, sample, 512, global_only=True)
    report = dict(
        gpu=torch.cuda.get_device_name(),
        record_ids=[r["record_id"] for r in clean],
        sample=info,
        results={},
        dev_tokens=sum(len(row["ids"]) for row in clean),
    )

    def evaluate(name, model, **kwargs):
        if name in report["results"]:
            raise ValueError("Repeated intervention")
        result = probe.score(teacher, model, dev, cfg)
        report["results"][name] = dict(**result, **kwargs)
        step = len(report["results"])
        emit("recall_dev", step=step, model=name, **result["scores"], **kwargs)
        atomic_json(ROOT / "runs/probe-results.json", report)

    return teacher, parent, train, dev, report, evaluate


def finish(report, expected):
    if len(report["results"]) != expected:
        raise ValueError("Missing comparisons")
    atomic_json(ROOT / "runs/probe-results.json", report)
    emit("probe_complete", step=expected, models=expected, examples=len(report["record_ids"]))


def main(run, name):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    args = parser.parse_args()
    tracking.start(name)
    try:
        run(base.read(args.profile))
    finally:
        tracking.finish()


def hook(g, store, mask, mod, args, kwargs):
    idx = g * 4 + kwargs["depth"]
    x = args[0]
    if mask is None:
        norm = x.reshape(-1, x.shape[-1]).float().square().sum(0)
        if idx not in store:
            store[idx] = [norm, mod.effective(idx % 4).float().square().sum(0)]
        else:
            store[idx][0].add_(norm)
    elif idx in mask:
        return (x * mask[idx].to(x.dtype),), kwargs
    return None


@contextlib.contextmanager
def observe(parent, store, mask):
    handles = []
    try:
        for g, blocks in enumerate(parent):
            handles.append(
                blocks[0]
                .projections["down_proj"]
                .register_forward_pre_hook(
                    functools.partial(hook, g, store, mask), with_kwargs=True
                )
            )
        yield
    finally:
        for h in handles:
            h.remove()


def select(energy, norm, method, n, seed):
    if method not in METHODS or not 1 <= n < len(norm) or norm.shape != energy.shape:
        raise ValueError("Unexpected width control")
    joint = energy * norm
    score = {"act": energy, "weight": norm}.get(method, joint)
    if method == "random":
        ids = torch.randperm(len(norm), generator=torch.Generator().manual_seed(seed))[:n].to(
            norm.device
        )
    else:
        ids = score.argsort(stable=True)[:n]
    mask = torch.ones_like(energy)
    mask[ids] = 0
    if method == "gain":
        mask = mask * (joint.sum() / (joint * mask).sum().clamp_min(1e-10)).sqrt().clamp(max=1.5)
    return mask


def roster():
    return [(f"{kind}-{n}", kind, n, (0, 1, 2)) for n in WIDTHS for kind in METHODS] + [
        (f"visit-{d}", "joint", 512, (d,)) for d in range(3)
    ]


@torch.no_grad()
def run(cfg):
    teacher, parent, train, _, report, evaluate = common(cfg, "ffn_study", PLAN)
    evaluate("full", parent)
    store = {}
    with observe(parent, store, None):
        probe.score(teacher, parent, train, cfg)
    if len(store) != 24 or any(len(m[0]) != 9216 for m in store.values()):
        raise ValueError("Incomplete FFN observations")
    for name, method, n, visits in roster():
        mask = {
            idx: select(a, b, method, n, PLAN["seed"] + idx)
            for idx, (a, b) in store.items()
            if idx % 4 in visits
        }
        saved = len(mask) * n * 3 * 2560 * 21 // 32
        with observe(parent, store, mask):
            evaluate(name, parent, projection_saving=saved, deleted=len(mask) * n)
    finish(report, 29)


if __name__ == "__main__":
    main(run, "ffn-structure")
