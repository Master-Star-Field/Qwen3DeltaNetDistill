"""Shared elements versus shared directions on matching thin FFNs."""

from statistics import mean

import torch

from occ_distill.models import shared_fragments as fragments
from occ_distill.training import ffn_study as study
from occ_distill.training import ffn_recovery as base
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit

PLAN = dict(
    lengths=[16, 32],
    atoms=1024,
    neighbors=[1, 2, 4],
    iterations=6,
    seed=9017,
    rank=64,
    ridge=0.1,
    removed=256,
    selection="act",
    random_control=2,
)


@torch.no_grad()
def run(cfg):
    teacher, parent, train, dev, report, evaluate = study.common(cfg, "fragment_study", PLAN)
    evaluate("full", parent)
    student, model, measured, _ = base.build(teacher, parent, train, cfg, PLAN["removed"])
    stats = base.sf.LossStats()
    with base.sf.observe(parent, model, stats):
        base.probe.score(teacher, parent, train, cfg)

    def assess(name, amount, **detail):
        if measured + amount > base.fmt.LIMIT:
            raise ValueError("Unexpected deployment budget")
        item = base.score(teacher, student, model, dev)
        trial = base.score(teacher, student, model, train)
        report["results"][name] = dict(
            **item, train=trial, tensor_bytes=measured + amount, correction_bytes=amount, **detail
        )
        emit(
            "recall_dev",
            step=len(report["results"]),
            model=name,
            tensor_bytes=measured + amount,
            correction_bytes=amount,
            train_kl=trial["scores"]["kl"],
            **item["scores"],
            **detail,
        )
        atomic_json(ROOT / "runs/probe-results.json", report)

    assess("thin", 0)
    private = base.sf.fit(stats, "private", PLAN["rank"], PLAN["ridge"])
    with base.sf.apply(model, private):
        assess("private", sum(t.numel() * t.element_size() for t in private.parameters()))
    for length in PLAN["lengths"]:
        for k, random in [(PLAN["random_control"], True)] + [(r, False) for r in PLAN["neighbors"]]:
            name = ("random" if random else "learned") + f"-{length}-{k}"
            pack, mats, errors = fragments.compile_bank(
                private,
                base.sf.SLOTS,
                length,
                PLAN["atoms"],
                k,
                PLAN["seed"],
                PLAN["iterations"],
                random=random,
            )
            with base.sf.apply(model, mats):
                assess(name, pack.bytes(), weight_nmse=mean(errors))
            del pack, mats
    study.finish(report, 11)


if __name__ == "__main__":
    study.main(run, "fragment-study")
