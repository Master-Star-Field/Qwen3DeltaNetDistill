"""Adapt every student component to one, two or zero skipped visits per episode."""

import math
import time
import argparse
from pathlib import Path
from statistics import mean

import torch

from occ_distill.models import skip_rank as skip
from occ_distill.models import train_depth as depth
from occ_distill.runtime import tracking
from occ_distill.training import network
from occ_distill.training import rank_probe as probe
from occ_distill.training import skip_probe as prior
from occ_distill.training import group_probe as base
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit

PLAN = {
    "seed": 8123,
    "epochs": 3,
    "steps": 768,
    "rank": 64,
    "epochs_tokens": 2051544,
    "route_per_32": [8, 16, 8],
    "weights": {"hidden": 0.1, "state": 0.1, "consistency": 0.1},
    "lr": {"loop": 0.000002, "attention": 0.000001, "tied": 3e-7, "bridge": 0.0005},
    "clip": 1,
    "warmup": 32,
    "dev_skip_first": 15,
    "eval_at": [0, 128, 256, 512, 768],
    "fixed": [[6, 2]],
    "double": [[5, 1], [6, 2]],
    "knn": 5,
    "kl_margin": 0.02,
    "ce_margin": 0.01,
}


def validate(cfg):
    if (
        cfg["depth"] != PLAN
        or cfg["active_groups"] != list(range(8))
        or cfg["budget"]["train"] != [256, 683848]
        or cfg["chunk_tokens"] != 512
        or cfg["subset_probe"]["sources"]["all"]["training.pt"]
        != "5e79f84c1cf526f2e80cc98f22e0c58c491a847090de390448bb85257c5817cb"
    ):
        raise ValueError("Unexpected depth experiment")


def step_loss(teacher, model, chunks, routes, training):
    from occ_distill.models.blocks import State

    state, reference = State(), State()
    meters = dict(kl=0.0, ce=0.0, hidden_nmse=0.0, state_nmse=0.0, consistency=0.0)
    offset = 0
    first = 0 if training else PLAN["dev_skip_first"]
    total = sum(c.ids.numel() for c in chunks)
    targets = total - 1 - first
    if targets < 1:
        raise ValueError("Missing scored targets")
    device = model.embedding.weight.device
    for chunk in chunks:
        width = chunk.ids.numel()
        _, valid, mask, rope = network.geometry(teacher, chunk.ids, offset)
        args = chunk.ids, valid, mask, rope
        if training and routes:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                full, _, updates = model(*args, reference, routes, capture=True)
            reference.detach()
        with (
            torch.set_grad_enabled(training),
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
        ):
            final, states, values = model(*args, state, routes)
            hidden = torch.stack(
                [
                    network.nmse(h, target.to(device))
                    for h, target in zip(states, chunk.outputs, strict=True)
                ]
            ).mean()
            recon = match = hidden.new_zeros(())
            if training and routes:
                recon = torch.stack([network.nmse(v, updates[g]) for g, v in values.items()]).mean()
                match = network.nmse(final, full)
            start = max(0, first - offset)
            scores, grad, kl, ce = depth.logits_with_tied_head(
                final[:, start:],
                chunk.final[:, start:].to(device),
                model.embedding.weight,
                teacher.embed_tokens.weight,
                chunk.targets[:, start:].to(device),
                targets,
            )
            factor = width / total
            w = PLAN["weights"]
            aux = factor * (w["hidden"] * hidden + w["state"] * recon + w["consistency"] * match)
            if training:
                torch.autograd.backward((scores, aux), (grad, None))
        state.detach()
        meters["kl"] += kl
        meters["ce"] += ce
        for key, v in (("hidden_nmse", hidden), ("state_nmse", recon), ("consistency", match)):
            meters[key] += float(v.detach()) * factor
        del scores, grad, states, values
        offset += width
    if not all(math.isfinite(v) for v in meters.values()):
        raise FloatingPointError("Invalid depth loss")
    if not training:
        del meters["state_nmse"], meters["consistency"]
    return meters


def average(rows):
    return {"scores": {k: mean(r[k] for r in rows) for k in rows[0]}, "rows": rows}


@torch.no_grad()
def evaluate(teacher, model, dev, step, cal, report):
    model.eval()

    def series(cache, route):
        return [step_loss(teacher, model, c, route, False) for c in cache]

    summary = {}
    for name, routes in (("full", ()), ("fixed", depth.FIXED), ("double", depth.DOUBLE)):
        summary[name] = average(series(dev, routes))
        emit("depth_" + name, step=step, passes=24 - len(routes), **summary[name]["scores"])
    if step == PLAN["steps"]:
        costs = [
            [step_loss(teacher, model, c, (route,), False)["kl"] for route in skip.ROUTES]
            for c in cal
        ]
        choices = skip.fit_routes(
            prior.features(teacher, cal),
            torch.tensor(costs),
            prior.features(teacher, dev),
            neighbors=PLAN["knn"],
        )
        per_route = [series(dev, (route,)) for route in skip.ROUTES]
        for name, ids in choices.items():
            summary["cal_" + name] = average([per_route[j][i] for i, j in enumerate(ids)])
            emit("depth_cal_" + name, step=step, passes=23, **summary["cal_" + name]["scores"])
        report.update(routes=skip.ROUTES, choices=choices, calibration=costs, route_dev=per_route)
    metrics = summary["fixed"]["scores"]
    control = summary["full"]["scores"]
    emit(
        "depth_dev",
        step=step,
        model="fixed",
        passes=23,
        **metrics,
        delta_kl=metrics["kl"] - control["kl"],
        delta_ce=metrics["ce"] - control["ce"],
        full_kl=control["kl"],
        double_kl=summary["double"]["scores"]["kl"],
        peak_training=torch.cuda.max_memory_allocated(),
    )
    report["results"][str(step)] = summary
    atomic_json(ROOT / "runs/probe-results.json", report)
    model.train()


def run(cfg):
    from occ_distill.data.prepare import load_records

    validate(cfg)
    teacher, sample, clean, info = probe.prepare(cfg, space=30)
    groups = base.restore(teacher, base.resolve_source(cfg, "all"))
    torch.manual_seed(PLAN["seed"])
    model = depth.DepthStudent(teacher, groups, PLAN["rank"]).cuda()
    if any(p.requires_grad for p in teacher.parameters()) or not all(
        p.requires_grad for p in model.parameters()
    ):
        raise RuntimeError("Student/teacher isolation failed")
    records = load_records("train")
    ids = {r["record_id"] for r in records}
    if len(records) != 256 or len(ids) != 256 or ids.intersection(r["record_id"] for r in clean):
        raise ValueError("Invalid independent split")
    dev = network.teacher_cache(teacher, clean, 512, global_only=True)
    sampled = {r["record_id"] for r in sample}
    prefixes = [
        dict(r, ids=r["ids"][:512], assistant=r["assistant"][:512])
        for r in records
        if r["record_id"] in sampled and not any(r["assistant"][:16])
    ]
    cal = network.teacher_cache(teacher, prefixes, 512, global_only=True)
    if len(cal) < 31:
        raise ValueError("Calibration changed")
    parts = model.parts()
    if {id(p) for p in model.parameters()} != {id(p) for v in parts.values() for p in v}:
        raise ValueError("Missing parameters")
    opt = torch.optim.AdamW(
        [dict(params=ps, lr=PLAN["lr"][key], label=key) for key, ps in parts.items()],
        fused=True,
        weight_decay=0,
    )
    routes = depth.plan(PLAN["seed"])
    report = dict(
        gpu=torch.cuda.get_device_name(),
        record_ids=[r["record_id"] for r in clean],
        sample=info,
        results={},
        dev_tokens=sum(len(r["ids"]) for r in clean),
        schedule=routes,
        trainable={k: sum(p.numel() for p in v) for k, v in parts.items()},
    )
    step = tokens = 0
    evaluate(teacher, model, dev, 0, cal, report)
    start = time.monotonic()
    for epoch in range(PLAN["epochs"]):
        for i in probe.order(len(records), epoch, 8031):
            route = routes[step]
            step += 1
            if step % 64 == 1:
                base.check_space(18)
            chunks = network.teacher_cache(teacher, [records[i]], 512, global_only=True)[0]
            opt.zero_grad(set_to_none=True)
            ratio = min(1.0, step / PLAN["warmup"]) * (
                0.55 + 0.45 * math.cos(math.pi * step / PLAN["steps"])
            )
            for p in opt.param_groups:
                p["lr"] = PLAN["lr"][p["label"]] * ratio
            stats = step_loss(teacher, model, chunks, route, True)
            if step == 1:
                depth.verify_grads(parts, True)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), PLAN["clip"], error_if_nonfinite=True
            )
            opt.step()
            tokens += len(records[i]["ids"])
            del chunks
            if step == 1 or step % 8 == 0:
                emit(
                    "depth_fit",
                    step=step,
                    model="trainable",
                    passes=24 - len(route),
                    tokens_seen=tokens,
                    tokens_sec=tokens / (time.monotonic() - start),
                    grad_norm=float(norm),
                    lr=opt.param_groups[0]["lr"],
                    **stats,
                )
            if step in PLAN["eval_at"]:
                opt.zero_grad(set_to_none=True)
                if step == PLAN["steps"]:
                    base.check_space(18)
                    report["checkpoint_bytes"] = probe.save(model, "depth", PLAN, step)
                evaluate(teacher, model, dev, step, cal, report)
    if step != 768 or tokens != 2051544:
        raise RuntimeError("Incomplete depth trajectory")
    emit("probe_complete", step=step, tokens_seen=tokens, examples=len(clean))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = base.read(parser.parse_args().profile)
    tracking.start("train-depth")
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
