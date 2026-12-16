"""Matched end-to-end training for local and tied low-rank students."""

import gc
import math
import time
import argparse
from pathlib import Path

import torch

from occ_distill.models import rank_loop as rank
from occ_distill.models import shared_basis as basis
from occ_distill.runtime import tracking
from occ_distill.training import network
from occ_distill.training import rank_probe as probe
from occ_distill.training import group_probe as base
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit

SCHEDULE = dict(
    seed=8031,
    epochs=3,
    local_epochs=1,
    prefix=512,
    lr=0.00007,
    factor_lr=0.00035,
    clip=1.0,
    eval_at=[0, 64, 128, 256, 320, 384, 512, 640, 768],
    local_lr=1.0,
    global_lr=0.30,
    warmup=12,
    min_frac=0.10,
    min_free_gib=30,
    save_max_kl=0.6,
    quality_gate=0.15,
    limit=2772477952,
    tokens=683848,
)


def validate(cfg):
    plan = cfg["joint"]
    if (
        plan["schedule"] != SCHEDULE
        or plan["mode"] not in ("rms", *basis.RANKS)
        or cfg["budget"]["train"] != [256, 683848]
        or cfg["active_groups"] != list(range(8))
        or cfg["chunk_tokens"] != 512
        or cfg["logit_tile"] != 64
        or cfg["hidden_weight"] != 0.1
        or not cfg["analytic_logit_gradient"]
    ):
        raise ValueError("Invalid matched training plan")
    mode = plan["mode"]
    if plan["rank"] != (256 if mode == "rms" else basis.RANKS[mode]):
        raise ValueError("Unexpected shared rank")


def scale(step):
    if not 1 <= step <= 768:
        raise ValueError("Invalid step")
    first = step <= 256
    progress = step if first else step - 256
    length = 256 if first else 512
    warmup = SCHEDULE["warmup"]
    high = SCHEDULE["local_lr" if first else "global_lr"]
    t = max(0, (progress - warmup) / (length - warmup))
    decay = 0.5 + 0.5 * math.cos(math.pi * t)
    low = SCHEDULE["min_frac"]
    return high * min(1.0, progress / warmup) * (low + (1 - low) * decay)


def local_step(teacher, groups, chunks):
    from occ_distill.models.blocks import State

    state = State()
    total = sum(c.ids.numel() for c in chunks)
    offset = 0
    updates = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for chunk in chunks:
            _, valid, _, _ = network.geometry(teacher, chunk.ids, offset)
            width = chunk.ids.numel()
            # Sum all groups before backward so autocast's shared basis can
            # participate in multiple groups without freeing the graph early.
            terms = []
            for g in range(8):
                x = chunk.inputs[g].cuda()
                y = chunk.outputs[g].cuda()
                pred = network.replacement(teacher, groups, g, x, state, valid)
                terms.append(network.nmse(pred.float() - x.float(), y.float() - x.float()))
            loss = torch.stack(terms).mean() * width / total
            loss.backward()
            updates.append(loss.detach())
            offset += width
            state.detach()
            torch.clear_autocast_cache()
    return dict(update_nmse=float(torch.stack(updates).sum()))


def initialize(teacher, cfg, sample):
    mode = cfg["joint"]["mode"]
    r = cfg["joint"]["rank"]
    if mode == "rms":
        with rank.Moments(teacher) as moments:
            network.teacher_cache(teacher, sample, 512, global_only=True)
        return rank.build(teacher, moments, mode, r, 5632, SCHEDULE["seed"]), rank.storage(mode, r)
    model, _ = basis.build(teacher, mode, r, SCHEDULE["seed"])
    return model, basis.budget(mode, r)


def run(cfg):
    from occ_distill.data.prepare import load_records

    validate(cfg)
    teacher, sample, clean, info = probe.prepare(cfg, space=SCHEDULE["min_free_gib"])
    dev = network.teacher_cache(teacher, clean, 512, global_only=True)
    records = load_records("train")
    if len(records) != 256 or sum(len(r["ids"]) for r in records) != SCHEDULE["tokens"]:
        raise ValueError("Unexpected episode budget")
    model, sizes = initialize(teacher, cfg, sample)
    rates = (SCHEDULE["lr"], SCHEDULE["factor_lr"])
    opt = torch.optim.AdamW(
        [
            {"params": params, "lr": lr}
            for params, lr in zip(rank.split_parameters(model), rates, strict=True)
        ],
        fused=True,
        weight_decay=0,
    )
    mode = cfg["joint"]["mode"]
    start = time.monotonic()
    report = dict(
        gpu=torch.cuda.get_device_name(),
        sample=info,
        mode=mode,
        results={},
        record_ids=[row["record_id"] for row in clean],
        dev_tokens=sum(len(row["ids"]) for row in clean),
        budget=sizes,
    )
    tokens = step = 0

    def validate_at():
        model.eval()
        result = probe.score(teacher, model, dev, cfg)
        model.train()
        elapsed = time.monotonic() - start
        metrics = dict(
            step=step,
            model=mode,
            **result["scores"],
            tokens_seen=tokens,
            peak_training=torch.cuda.max_memory_allocated(),
            seconds=elapsed,
            estimated_bytes=sizes["estimated_bytes"],
        )
        emit("graft_dev", **metrics)
        report["results"][str(step)] = dict(**result, tokens_seen=tokens, seconds=elapsed)
        atomic_json(ROOT / "runs/probe-results.json", report)

    validate_at()
    for epoch in range(SCHEDULE["epochs"]):
        local = epoch < SCHEDULE["local_epochs"]
        for i in probe.order(len(records), epoch, SCHEDULE["seed"]):
            step += 1
            if step % 64 == 1:
                base.check_space(6)
            chunks = network.teacher_cache(teacher, [records[i]], 512, global_only=not local)[0]
            opt.zero_grad(set_to_none=True)
            for params, lr in zip(opt.param_groups, rates, strict=True):
                params["lr"] = lr * scale(step)
            stats = (
                local_step(teacher, model, chunks)
                if local
                else network.sequence(teacher, model, chunks, cfg, phase="global", backward=True)
            )
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), SCHEDULE["clip"], error_if_nonfinite=True
            )
            opt.step()
            tokens += len(records[i]["ids"])
            if step == 1 or step % 8 == 0:
                emit(
                    "graft_fit",
                    step=step,
                    epoch=epoch,
                    model=mode,
                    grad_norm=float(norm),
                    lr=opt.param_groups[0]["lr"],
                    tokens_seen=tokens,
                    tokens_sec=tokens / (time.monotonic() - start),
                    **{k: v for k, v in stats.items() if not k.startswith("output_nmse_")},
                )
            del chunks
            if step in SCHEDULE["eval_at"]:
                validate_at()
        gc.collect()
    if step != 768 or tokens != 2051544:
        raise ValueError("Incomplete joint student training")
    kl = report["results"][str(step)]["scores"]["kl"]
    report["qualified"] = kl <= SCHEDULE["quality_gate"]
    if kl <= SCHEDULE["save_max_kl"]:
        report["checkpoint_bytes"] = probe.save(model, mode, sizes, step)
    atomic_json(ROOT / "runs/probe-results.json", report)
    emit("probe_complete", step=step, models=1, examples=len(clean), tokens_seen=tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    args = parser.parse_args()
    tracking.start("joint-rank")
    try:
        run(base.read(args.profile))
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
