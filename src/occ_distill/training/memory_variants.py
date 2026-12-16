"""Train three ways of sharing history against the same #82 head masks."""

import gc
import math
import time
import argparse
from pathlib import Path

import torch
from torch import nn

from occ_distill.models import memory_variants as m
from occ_distill.runtime import tracking
from occ_distill.training import network
from occ_distill.training import rank_probe as probe
from occ_distill.training import group_probe as base
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit

PLAN = {
    "source82": "5253962076ed2a4d163384e054bf0ac6ec893b92392b30e6473a5bc325cad74b",
    "targets": [[1, 7], [0, 13], [1, 5], [10, 13], [9, 8], [10, 3], [1, 12], [10, 11]],
    "arms": ["transport", "private", "refine"],
    "count": 1,
    "rank": 32,
    "seed": 8223,
    "epochs": 1,
    "steps_per_arm": 256,
    "tokens_per_arm": 683848,
    "lr": 0.002,
    "scale_lr": 0.005,
    "clip": 1,
    "eval_at": [0, 64, 128, 256],
    "kl_margin": 0.02,
    "ce_margin": 0.01,
}


def validate(cfg):
    if (
        cfg["memory"] != PLAN
        or cfg["active_groups"] != list(range(8))
        or cfg["budget"]["train"] != [256, 683848]
        or cfg["chunk_tokens"] != 512
        or cfg["global_gradient_chunks"] != 1
        or tuple(PLAN["arms"]) != m.MODES
        or cfg["subset_probe"]["sources"]["all"]["training.pt"]
        != "5e79f84c1cf526f2e80cc98f22e0c58c491a847090de390448bb85257c5817cb"
    ):
        raise ValueError("Unexpected shared memory configuration")


def build(parent, mode):
    bank = nn.ModuleList(m.Bank(mode, pair, rank=PLAN["rank"]) for pair in PLAN["targets"]).cuda()
    groups = nn.ModuleList(
        nn.ModuleList([m.SharedGroup(cell[0], unit)])
        for cell, unit in zip(parent, bank, strict=True)
    )
    return bank, groups


def recurrent_saved(mode):
    # 16 visits, two value heads removed. The private state has smaller V.
    return 16 * 2 * 128 * (128 - (PLAN["rank"] if mode == "private" else 0)) * 4


def arm(teacher, parent, train, dev, mode, cfg, offset, report):
    torch.manual_seed(PLAN["seed"])
    bank, groups = build(parent, mode)
    gains = [p for n, p in bank.named_parameters() if n.endswith(".scale")]
    other = [p for n, p in bank.named_parameters() if not n.endswith(".scale")]
    opt = torch.optim.AdamW(
        [dict(params=gains, lr=PLAN["scale_lr"]), dict(params=other, lr=PLAN["lr"])],
        fused=True,
        weight_decay=0,
    )
    item = dict(
        dev={},
        parameters=sum(p.numel() for p in bank.parameters()),
        recurrent_bytes_saved=recurrent_saved(mode),
    )
    report["results"][mode] = item
    step = tokens = 0
    start = time.monotonic()

    def evaluate():
        groups.eval()
        value = probe.score(teacher, groups, dev, cfg)
        groups.train(False)
        bank.train()
        stats = value["scores"]
        value["tokens_seen"] = tokens
        item["dev"][str(step)] = value
        full = report["results"]["full"]["scores"]
        drop = report["results"]["drop"]["scores"]
        numbers = dict(
            arm_step=step,
            tokens_seen=tokens,
            delta_full_kl=stats["kl"] - full["kl"],
            delta_drop_kl=stats["kl"] - drop["kl"],
            scale_abs=float(torch.stack([p.detach().tanh().abs().mean() for p in gains]).mean()),
            state_bytes_saved=recurrent_saved(mode),
            **stats,
        )
        emit("recall_dev", step=offset + step, model=mode, **numbers)
        emit("memory_" + mode, step=offset + step, **numbers)
        atomic_json(ROOT / "runs/probe-results.json", report)

    evaluate()
    for i in probe.order(len(train), 0, PLAN["seed"]):
        step += 1
        if step % 64 == 1:
            base.check_space(10)
        chunks = network.teacher_cache(teacher, [train[i]], 512, global_only=True)[0]
        opt.zero_grad(set_to_none=True)
        ratio = min(1.0, step / 12) * (0.55 + 0.45 * math.cos(math.pi * step / 256))
        for p, rate in zip(opt.param_groups, (PLAN["scale_lr"], PLAN["lr"]), strict=True):
            p["lr"] = rate * ratio
        stats = network.sequence(teacher, groups, chunks, cfg, phase="global", backward=True)
        norm = torch.nn.utils.clip_grad_norm_(
            bank.parameters(), PLAN["clip"], error_if_nonfinite=True
        )
        if step == 1 and (any(p.grad is None for p in bank.parameters()) or float(norm) <= 0):
            raise RuntimeError("Inactive memory gradient")
        opt.step()
        tokens += len(train[i]["ids"])
        del chunks
        if step == 1 or step % 8 == 0:
            emit(
                "recall_fit",
                step=offset + step,
                arm_step=step,
                model=mode,
                grad_norm=float(norm),
                tokens_seen=tokens,
                tokens_sec=tokens / (time.monotonic() - start),
                lr=opt.param_groups[1]["lr"],
                kl=stats["kl"],
                ce=stats["ce"],
                hidden_nmse=stats["hidden_nmse"],
            )
        if step in PLAN["eval_at"]:
            evaluate()
    if step != PLAN["steps_per_arm"] or tokens != PLAN["tokens_per_arm"]:
        raise RuntimeError("Incomplete memory run")
    item["scores"] = item["dev"][str(step)]["scores"]
    item["checkpoint_bytes"] = probe.save(bank, mode, dict(mode=mode, parent=26, plan=PLAN), step)
    atomic_json(ROOT / "runs/probe-results.json", report)
    return step


def run(cfg):
    from occ_distill.data.prepare import load_records

    validate(cfg)
    teacher, _, clean, info = probe.prepare(cfg, space=30)
    parent = base.restore(teacher, base.resolve_source(cfg, "all"))
    train = load_records("train")
    ids = {r["record_id"] for r in train}
    if len(train) != 256 or len(ids) != 256 or ids.intersection(r["record_id"] for r in clean):
        raise ValueError("Contaminated or incomplete training split")
    dev = network.teacher_cache(teacher, clean, 512, global_only=True)
    full = probe.score(teacher, parent, dev, cfg)
    bank, masked = build(parent, "transport")
    with torch.no_grad():
        for reader in bank.modules():
            if isinstance(reader, m.Reader):
                reader.scale.zero_()
        drop = probe.score(teacher, masked, dev, cfg)
    del bank, masked
    report = dict(
        gpu=torch.cuda.get_device_name(),
        record_ids=[r["record_id"] for r in clean],
        dev_tokens=sum(len(r["ids"]) for r in clean),
        sample=info,
        results=dict(full=full, drop=drop),
    )
    for label, result in report["results"].items():
        emit("memory_" + label, step=0, **result["scores"])
    total = 0
    for mode in PLAN["arms"]:
        total += arm(teacher, parent, train, dev, mode, cfg, total, report)
        gc.collect()
        torch.cuda.empty_cache()
    emit(
        "probe_complete",
        step=total,
        models=3,
        examples=len(clean),
        tokens_seen=total // 256 * 683848,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = base.read(parser.parse_args().profile)
    tracking.start("memory-variants")
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
