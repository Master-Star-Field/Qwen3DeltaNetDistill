"""Select pairs using train-only principal angles, never the dev outcomes."""

import torch

from occ_distill.models import matched_basis as mb
from occ_distill.training import ffn_study as study
from occ_distill.training import ffn_recovery as base
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit

PLAN = dict(
    rank=288,
    measure_rank=128,
    removed=256,
    ridge=0.1,
    seed=8881,
    methods=["adjacent", "best", "worst", "random"],
    matchings=105,
)


@torch.no_grad()
def run(cfg):
    teacher, parent, train, dev, report, evaluate = study.common(cfg, "matched_study", PLAN)
    evaluate("full", parent)
    student, model, measured, _ = base.build(teacher, parent, train, cfg, PLAN["removed"])
    stats = base.sf.LossStats()
    with base.sf.observe(parent, model, stats):
        base.probe.score(teacher, parent, train, cfg)
    data, similarity = mb.geometry(stats, PLAN["measure_rank"], PLAN["ridge"])
    plans = mb.pairings(similarity, PLAN["seed"])
    report.update(similarity=similarity.tolist(), plans=plans)

    def assess(name, byte_count):
        result = base.score(teacher, student, model, dev)
        trial = base.score(teacher, student, model, train)
        report["results"][name] = dict(**result, tensor_bytes=byte_count, train=trial)
        emit(
            "recall_dev",
            step=len(report["results"]),
            model=name,
            tensor_bytes=byte_count,
            train_kl=trial["scores"]["kl"],
            **result["scores"],
        )
        atomic_json(ROOT / "runs/probe-results.json", report)

    assess("thin", measured)
    for method in PLAN["methods"]:
        for condition in (False, True):
            pairs = plans[method]["pairs"]
            bank = mb.fit(stats, data, pairs, PLAN["rank"], PLAN["ridge"], conditioned=condition)
            side = sum(p.numel() for p in bank.parameters())
            if side != base.sf.size("pairs", PLAN["rank"]) or measured + 2 * side > base.fmt.LIMIT:
                raise ValueError("Unintended parameter copies")
            with base.sf.apply(model, bank):
                assess(method + ("-conditional" if condition else ""), measured + 2 * side)
    study.finish(report, 10)


if __name__ == "__main__":
    study.main(run, "matched-basis")
