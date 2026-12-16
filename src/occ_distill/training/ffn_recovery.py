"""Separate structural knowledge loss from a fixed storage format on #26."""

import gc

import torch

from occ_distill.models import shared_ffn as sf
from occ_distill.models import fixed_storage as fmt
from occ_distill.training import ffn_study as study
from occ_distill.training import rank_probe as probe
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.training.paired_heads import score


def identify(teacher, parent, train, cfg, n):
    store = {}
    with study.observe(parent, store, None):
        probe.score(teacher, parent, train, cfg)
    keep = {i: torch.where(study.select(a, b, "act", n, 0) > 0)[0] for i, (a, b) in store.items()}
    if len(keep) != 24 or any(len(idx) != 9216 - n for idx in keep.values()):
        raise RuntimeError("Not all FFNs were compacted")
    return keep


def build(teacher, parent, train, cfg, n, *, save=False):
    keep = identify(teacher, parent, train, cfg, n) if n else {}
    tensors = {}
    student, model = fmt.backbone(teacher, parent, keep, store=tensors)
    measured = fmt.payload(tensors)
    approx = fmt.expected_bytes(n, 0)
    if abs(measured - approx) > 8192:
        raise ValueError(f"Payload drift measured={measured} expected={approx}")
    return student, model, measured, tensors if save else None


PLAN = dict(
    removed=256, selection="act", ridge=0.1, ranks=sf.RANKS, cap=fmt.LIMIT, train=32, dev=19
)


@torch.no_grad()
def run(cfg):
    teacher, parent, train, dev, report, evaluate = study.common(cfg, "ffn_recovery", PLAN)
    evaluate("full", parent)

    def assess(name, network, groups, size, parameters=0):
        result = score(teacher, network, groups, dev)
        trial = score(teacher, network, groups, train)
        if size > fmt.LIMIT:
            raise ValueError(f"{name} exceeds fixed payload budget")
        data = dict(**result, train=trial, tensor_bytes=size, side_parameters=parameters)
        report["results"][name] = data
        emit(
            "recall_dev",
            step=len(report["results"]),
            model=name,
            tensor_bytes=size,
            side_parameters=parameters,
            train_kl=trial["scores"]["kl"],
            **result["scores"],
        )
        atomic_json(ROOT / "runs/probe-results.json", report)

    reference, groups, size, _ = build(teacher, parent, train, cfg, 0)
    assess("uniform", reference, groups, size)
    del reference, groups
    gc.collect()
    torch.cuda.empty_cache()
    student, model, bytes_short, _ = build(teacher, parent, train, cfg, PLAN["removed"])
    assess("thin", student, model, bytes_short)
    stats = sf.LossStats()
    with sf.observe(parent, model, stats):
        probe.score(teacher, parent, train, cfg)
    if sorted(stats.xx) != list(sf.SLOTS):
        raise ValueError("Incomplete activation cache")
    for mode, r in PLAN["ranks"].items():
        bank = sf.fit(stats, mode, r, PLAN["ridge"])
        side = sum(p.numel() for p in bank.parameters())
        if side != sf.size(mode, r):
            raise ValueError("Unintended parameter copies")
        with sf.apply(model, bank):
            assess(mode, student, model, bytes_short + 2 * side, side)
        del bank
    study.finish(report, 8)


if __name__ == "__main__":
    study.main(run, "ffn-recovery")
