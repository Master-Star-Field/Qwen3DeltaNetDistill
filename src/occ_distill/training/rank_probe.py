"""Pre-registered comparison on guarded training fragments and disjoint dev prefixes."""

import gc
import math
import time
import random
import argparse
from pathlib import Path
from statistics import mean

import torch

from occ_distill.models import rank_loop as rank
from occ_distill.runtime import tracking
from occ_distill.training import network
from occ_distill.training import group_probe as base
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.events import ROOT, emit

MODES = {"raw": 256, "rms": 256, "mean": 160, "width": 0}
PLAN = dict(
    modes=MODES,
    width=5632,
    calibration=32,
    dev=19,
    prefix=512,
    epochs=3,
    local_epochs=2,
    seed=8031,
    lr=0.00007,
    factor_lr=0.00035,
    min_free_gib=12,
    max_kl=0.15,
    bound=rank.TARGET,
    clip=1.0,
    precision="BF16 forward, FP32 master/Adam/state, forecast W8 core and BF16 factors",
)


def validate(cfg):
    if cfg["rank_probe"] != PLAN or cfg["active_groups"] != list(range(8)):
        raise ValueError("Unexpected rank test")
    if cfg["chunk_tokens"] != 512 or cfg["seed"] != 2926 or cfg["logit_tile"] != 64:
        raise ValueError("Unexpected trajectory configuration")
    for mode, r in MODES.items():
        if rank.storage(mode, r or 1, PLAN["width"])["estimated_bytes"] > rank.TARGET:
            raise ValueError("Over-budget architecture")


def prepare(cfg, *, space=12):
    from occ_distill.data.prepare import load_records
    from occ_distill.models.blocks import load_teacher

    path = Path((ROOT / "runs/model-path.txt").read_text().strip())
    manifest = base.verify_inputs(
        ROOT / "data", ROOT / "data/evaluation", path / "tokenizer.json", cfg["manifest_sha256"]
    )
    base.check_profile(cfg, manifest)
    base.verify_evaluation_files(cfg)
    base.source_identity(path, cfg)
    base.check_space(space)
    train, dev = load_records("train"), load_records("validation")
    sample, plan, flags = base.prepare(train, dev, cfg)
    clean = [
        dict(r, ids=r["ids"][:512], assistant=r["assistant"][:512])
        for r, keep in zip(dev, flags, strict=True)
        if keep
    ]
    if len(clean) != 19 or len(sample) != 32 or plan["tokens"] != 14693:
        raise ValueError("Wrong membership")
    if {r["record_id"] for r in clean} & {r["record_id"] for r in sample}:
        raise ValueError("Overlapping train and validation")
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    atomic_json(ROOT / "runs/probe-config.json", cfg)
    teacher, _ = load_teacher(ROOT)
    return teacher, sample, clean, plan


def order(n, epoch, seed):
    indices = list(range(n))
    random.Random(seed + epoch).shuffle(indices)
    return indices


@torch.no_grad()
def score(teacher, groups, dev, cfg):
    items = [network.sequence(teacher, groups, chunks, cfg, phase="global") for chunks in dev]
    scores = {k: mean(r[k] for r in items) for k in ("kl", "ce", "hidden_nmse")}
    if not all(math.isfinite(x) for x in scores.values()):
        raise FloatingPointError("Non-finite dev metrics")
    return dict(scores=scores, rows=items)


def local_step(teacher, groups, chunks):
    from occ_distill.models.blocks import State

    if len(chunks) != 1:
        raise ValueError("Independent fragments only")
    chunk = chunks[0]
    state = State()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        _, valid, _, _ = network.geometry(teacher, chunk.ids, 0)
        terms = []
        for g in range(8):
            clean = chunk.inputs[g].cuda()
            target = chunk.outputs[g].cuda()
            pred = network.replacement(teacher, groups, g, clean, state, valid)
            # Normalize by the group update, so the residual shortcut cannot mask failure.
            loss = network.nmse(pred.float() - clean.float(), target.float() - clean.float())
            (loss / 8).backward()
            terms.append(loss.detach())
        return {"update_nmse": float(torch.stack(terms).mean())}


def save(groups, tag, detail, step):
    base.check_space(10)
    path = ROOT / "checkpoints" / tag
    path.mkdir(parents=True, exist_ok=False)
    tmp = path / "model.pt.partial"
    torch.save({k: v.detach().cpu() for k, v in groups.state_dict().items()}, tmp)
    target = path / "model.pt"
    tmp.replace(target)
    atomic_json(
        path / "config.json", dict(tag=tag, detail=detail, step=step, sha256=sha256(target))
    )
    (path / "READY").write_text("ok\n")
    return target.stat().st_size


def train_arm(teacher, train, dev, moments, mode, cfg, offset):
    spec = cfg["rank_probe"]
    r = spec["modes"][mode] or 1
    seed = spec["seed"]
    sizes = rank.storage(mode, r, spec["width"])
    torch.cuda.reset_peak_memory_stats()
    groups = rank.build(teacher, moments, mode, r, spec["width"], seed)
    opt = torch.optim.AdamW(
        [
            {"params": p, "lr": lr}
            for p, lr in zip(
                rank.split_parameters(groups), (spec["lr"], spec["factor_lr"]), strict=True
            )
        ],
        fused=True,
        weight_decay=0,
    )
    start = time.monotonic()
    results = {}

    def evaluate(step):
        groups.eval()
        res = score(teacher, groups, dev, cfg)
        results[str(step)] = res
        emit(
            "rank_dev",
            step=offset + step,
            arm_step=step,
            model=mode,
            estimated_bytes=sizes["estimated_bytes"],
            **res["scores"],
        )
        groups.train()

    evaluate(0)
    track = []
    step = 0
    for epoch in range(spec["epochs"]):
        local = epoch < spec["local_epochs"]
        for idx in order(len(train), epoch, seed):
            step += 1
            opt.zero_grad(set_to_none=True)
            scale = 1 if local else 0.2
            for arm, lr in zip(opt.param_groups, (spec["lr"], spec["factor_lr"]), strict=True):
                arm["lr"] = lr * scale * min(1.0, step / 6)
            stats = (
                local_step(teacher, groups, train[idx])
                if local
                else network.sequence(
                    teacher, groups, train[idx], cfg, phase="global", backward=True
                )
            )
            norm = torch.nn.utils.clip_grad_norm_(
                groups.parameters(), spec["clip"], error_if_nonfinite=True
            )
            opt.step()
            keep = {k: v for k, v in stats.items() if not k.startswith("output_nmse_")}
            point = dict(
                step=offset + step,
                arm_step=step,
                model=mode,
                grad_norm=float(norm),
                lr=opt.param_groups[0]["lr"],
                **keep,
            )
            if step == 1 or step % 8 == 0:
                emit("rank_fit", **point)
            track.append(point)
        evaluate(step)
    selected = results[str(step)]["scores"]["kl"] <= spec["max_kl"]
    training_bytes = save(groups, mode, sizes, step) if selected else None
    return dict(
        dev=results,
        train=track,
        seconds=time.monotonic() - start,
        peak_training=torch.cuda.max_memory_allocated(),
        checkpoint_bytes=training_bytes,
        eligible=selected,
        **sizes,
    )


def run(cfg):
    validate(cfg)
    teacher, sample, clean, plan = prepare(cfg)
    with rank.Moments(teacher) as moments:
        train = network.teacher_cache(teacher, sample, 512)
    if len(moments) != 144:
        raise ValueError(f"Bad teacher calibration count {len(moments)}")
    dev = network.teacher_cache(teacher, clean, 512)
    out = ROOT / "runs"
    report = dict(
        gpu=torch.cuda.get_device_name(),
        sample=plan,
        results={},
        record_ids=[row["record_id"] for row in clean],
        dev_tokens=sum(len(row["ids"]) for row in clean),
    )
    total = 0
    for mode in MODES:
        emit("rank_init", model=mode, step=total)
        item = train_arm(teacher, train, dev, moments, mode, cfg, total)
        report["results"][mode] = item
        total += len(item["train"])
        atomic_json(out / "probe-results.json", report)
        gc.collect()
        torch.cuda.empty_cache()
    if total != 384:
        raise ValueError("Incomplete trajectory")
    emit(
        "probe_complete",
        step=total,
        models=len(MODES),
        eligible=sum(a["eligible"] for a in report["results"].values()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    args = parser.parse_args()
    tracking.start("rank-probe")
    try:
        run(base.read(args.profile))
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
