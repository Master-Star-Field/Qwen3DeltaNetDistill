"""Independent, matched B/C and D runs against the archived #86 baseline."""

import gc
import time
import argparse
from pathlib import Path
from contextlib import nullcontext

import torch

from occ_distill.models import rank_variants as variants
from occ_distill.runtime import tracking
from occ_distill.training import network
from occ_distill.training import joint_rank as joint
from occ_distill.training import rank_probe as probe
from occ_distill.training import group_probe as base
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit

PLANS = {"rank_bc": ["B", "C"], "rank_match": ["D"]}


def validate(cfg):
    joint.validate(cfg)
    v = cfg["comparison"]
    if (
        v["arms"] != PLANS[v["name"]]
        or v["control"] != 86
        or cfg["joint"]["mode"] != "rms"
        or v["sketch"] != 384
        or cfg["global_gradient_chunks"] != 1
        or cfg["ce_weight"] != 0
        or cfg["temperature"] != 1
    ):
        raise ValueError("Incompatible comparison")
    return v


def train(teacher, records, dev, moments, sketch, mode, cfg, offset, report):
    s = joint.SCHEDULE
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    model, sizes, diag = variants.build(teacher, moments, mode, s["seed"], sketch)
    if diag:
        atomic_json(ROOT / "runs" / "permutations.json", diag)
    opt = torch.optim.AdamW(
        [
            {"params": params, "lr": lr}
            for params, lr in zip(
                joint.rank.split_parameters(model), (s["lr"], s["factor_lr"]), strict=True
            )
        ],
        fused=True,
        weight_decay=0,
    )
    arm = dict(dev={}, budget=sizes)
    report["results"][mode] = arm
    step = tokens = 0

    def evaluate():
        model.eval()
        result = probe.score(teacher, model, dev, cfg)
        model.train()
        gains = [
            p.detach().square().mean() for n, p in model.named_parameters() if n.endswith(".gain")
        ]
        scale = float(torch.stack(gains).mean().sqrt()) if gains else 0.0
        metrics = dict(
            arm_step=step,
            tokens_seen=tokens,
            gain_rms=scale,
            estimated_bytes=sizes["estimated_bytes"],
            seconds=time.monotonic() - start,
            peak_training=torch.cuda.max_memory_allocated(),
        )
        result.update(metrics)
        arm["dev"][str(step)] = result
        emit("graft_dev", step=offset + step, model=mode, **metrics, **result["scores"])
        emit("variant_" + mode, step=offset + step, **metrics, **result["scores"])
        atomic_json(ROOT / "runs/probe-results.json", report)

    evaluate()
    for epoch in range(s["epochs"]):
        local = epoch < s["local_epochs"]
        for i in probe.order(len(records), epoch, s["seed"]):
            step += 1
            if step % 64 == 1:
                base.check_space(10)
            chunks = network.teacher_cache(teacher, [records[i]], 512, global_only=not local)[0]
            opt.zero_grad(set_to_none=True)
            for params, lr in zip(opt.param_groups, (s["lr"], s["factor_lr"]), strict=True):
                params["lr"] = lr * joint.scale(step)
            stats = (
                joint.local_step(teacher, model, chunks)
                if local
                else network.sequence(teacher, model, chunks, cfg, phase="global", backward=True)
            )
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), s["clip"], error_if_nonfinite=True
            )
            opt.step()
            tokens += len(records[i]["ids"])
            if step == 1 or step % 8 == 0:
                emit(
                    "graft_fit",
                    step=offset + step,
                    arm_step=step,
                    model=mode,
                    tokens_seen=tokens,
                    epoch=epoch,
                    lr=opt.param_groups[0]["lr"],
                    grad_norm=float(norm),
                    tokens_sec=tokens / (time.monotonic() - start),
                    **{k: v for k, v in stats.items() if not k.startswith("output_nmse_")},
                )
            del chunks
            if step in s["eval_at"]:
                evaluate()
    if step != 768 or tokens != 2051544:
        raise RuntimeError("Incomplete trajectory")
    arm["scores"] = arm["dev"][str(step)]["scores"]
    arm["qualified"] = arm["scores"]["kl"] <= s["quality_gate"]
    arm["checkpoint_bytes"] = probe.save(model, mode, dict(**sizes, mode=mode), step)
    atomic_json(ROOT / "runs/probe-results.json", report)
    return step


def run(cfg):
    from occ_distill.data.prepare import load_records

    spec = validate(cfg)
    teacher, sample, clean, plan = probe.prepare(cfg, space=30)
    records = load_records("train")
    if len(records) != 256 or sum(len(r["ids"]) for r in records) != 683848:
        raise ValueError("Incorrect corpus")
    if {r["record_id"] for r in records} & {r["record_id"] for r in clean}:
        raise ValueError("Dev/train overlap")
    dev = network.teacher_cache(teacher, clean, 512, global_only=True)
    sink = (
        variants.ActivationSketch(teacher, joint.SCHEDULE["seed"], spec["sketch"])
        if spec["arms"] == ["D"]
        else nullcontext()
    )
    with joint.rank.Moments(teacher) as moments, sink as sketch:
        network.teacher_cache(teacher, sample, 512, global_only=True)
    report = dict(
        gpu=torch.cuda.get_device_name(),
        record_ids=[r["record_id"] for r in clean],
        sample=plan,
        results={},
        control=86,
        dev_tokens=sum(len(r["ids"]) for r in clean),
    )
    total = 0
    for mode in spec["arms"]:
        total += train(teacher, records, dev, moments, sketch, mode, cfg, total, report)
        gc.collect()
        torch.cuda.empty_cache()
    emit(
        "probe_complete",
        step=total,
        models=len(spec["arms"]),
        examples=len(clean),
        tokens_seen=2051544 * len(spec["arms"]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = base.read(parser.parse_args().profile)
    tracking.start(validate(cfg)["name"])
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
