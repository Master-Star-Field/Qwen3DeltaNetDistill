"""Hold #26 fixed; learn selected recurrent readers or a common value dictionary."""

import time
from statistics import mean

import torch
from torch import nn

from occ_distill.models import matched_memory as mem
from occ_distill.training import network
from occ_distill.training import elastic_suite as common
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit


@torch.no_grad()
def align(teacher, parent, cal, plan, cfg):
    stats = mem.Alignment(plan["targets"])
    probe = mem.wrap(parent, mem.Observe(stats)).eval()
    for i, r in enumerate(common.prefix(cal)):
        network.sequence(teacher, probe, common.chunks(teacher, r), cfg, phase="global")
        if (i + 1) % 40 == 0:
            emit("memory_alignment", step=0, checked=i + 1)
    return stats.fit(plan["basis_rank"])


@torch.no_grad()
def examine(teacher, models, rows, cfg, step):
    recorded = {name: [] for name in models}
    for i, r in enumerate(rows):
        cache = common.chunks(teacher, r)
        for name, net in models.items():
            item = network.sequence(teacher, net, cache, cfg, phase="global")
            recorded[name].append(dict(item))
        if (i + 1) % 32 == 0:
            emit("memory_scan", step=step, checked=i + 1, total=len(rows))
    return {name: common.pack(items) for name, items in recorded.items()}


def make_bank(case, plan, source, basis):
    if case == "basis":
        return mem.Basis(basis)
    return nn.ModuleList(
        mem.Matched(case, pair, donor, rank=plan["state_rank"])
        for pair, donor in zip(plan["targets"], source, strict=True)
    )


def assess(teacher, parent, bank, groups, dev, cfg, case, record, step):
    final = step == common.STEPS
    plan = cfg["elastic"]
    groups.eval()
    rows = dev if final else common.prefix(common.stratified(dev, 24, 2191))
    models = {case: groups}
    if not step or final:
        models["full"] = parent
        if case != "basis":
            disabled = (
                make_bank("transport", plan, record["sources"], None).cuda().requires_grad_(False)
            )
            for unit in disabled:
                for reader in unit.readers:
                    reader.scale.zero_()
            models["drop"] = mem.wrap(parent, disabled).eval()
    results = examine(teacher, models, rows, cfg, step)
    full = results["full"] if "full" in results else record["results"]["0"]["full"]
    for name, value in results.items():
        scores = value["scores"]
        kl = scores["kl"] - full["scores"]["kl"]
        ce = scores["ce"] - full["scores"]["ce"]
        value.update(
            delta_kl=kl, delta_ce=ce, qualified=kl <= plan["kl_margin"] and ce <= plan["ce_margin"]
        )
        emit(
            ("confirm_" if final else "screen_") + name,
            step=step,
            examples=len(rows),
            delta_kl=kl,
            delta_ce=ce,
            **scores,
        )
    record["results"][str(step)] = results
    record.setdefault("splits", {})[str(step)] = dict(records=len(rows), full_context=final)
    if final:
        record["checkpoint_bytes"] = common.save(bank, case, dict(sources=record["sources"]))
    atomic_json(ROOT / "runs/probe-results.json", record)
    bank.train()


def run(teacher, train, dev, cal, cfg, case, record):
    plan = cfg["elastic"]
    parent = common.base.restore(teacher, common.base.resolve_source(cfg, "all"))
    sources, scores, basis, energy = align(teacher, parent, cal, plan, cfg)
    torch.manual_seed(common.SEED)
    bank = make_bank(case, plan, sources, basis).cuda()
    groups = mem.wrap(parent, bank).eval()
    scale = [p for n, p in bank.named_parameters() if n.endswith(".scale")]
    other = [p for n, p in bank.named_parameters() if not n.endswith(".scale")]
    if any(p.requires_grad for p in parent.parameters()):
        raise RuntimeError("Parent was unfrozen")
    sizes = sum(p.numel() for p in bank.parameters())
    saving = mem.savings(case, plan["state_rank"], plan["basis_rank"])
    record.update(
        sources=sources,
        cka_by_reader=scores,
        basis_energy=energy,
        parameters=sizes,
        recurrent_bytes_saved=saving,
    )
    metrics = dict(
        state_saved_mib=saving / 2**20,
        trainable=sizes,
        basis_energy=energy,
        source_changes=sum(
            int(i != t[0]) for s, t in zip(sources, plan["targets"], strict=True) for i in s
        ),
    )
    emit("memory_plan", step=0, **metrics)
    opt = torch.optim.AdamW(
        [
            dict(params=ps, label=label, lr=plan["learning_rates"][label])
            for label, ps in (("map", other), ("scale", scale))
            if ps
        ],
        weight_decay=0,
        fused=True,
    )
    assess(teacher, parent, bank, groups, dev, cfg, case, record, 0)
    total = 0
    start = time.monotonic()
    for step, r, ratio in common.steps(train):
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group["lr"] = plan["learning_rates"][group["label"]] * ratio
        values = network.sequence(
            teacher, groups, common.chunks(teacher, r), cfg, phase="global", backward=True
        )
        norm = torch.nn.utils.clip_grad_norm_(bank.parameters(), 1.0, error_if_nonfinite=True)
        if step == 1 and (any(p.grad is None for p in bank.parameters()) or not norm > 0):
            raise RuntimeError("Reader not trained")
        opt.step()
        total += len(r["ids"])
        if step == 1 or step % 16 == 0 or step == common.STEPS:
            info = (
                dict(scale_abs=mean(float(p.detach().tanh().abs().mean()) for p in scale))
                if scale
                else {}
            )
            emit(
                "elastic_fit",
                step=step,
                model=case,
                tokens_seen=total,
                tokens_sec=total / (time.monotonic() - start),
                grad_norm=float(norm),
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                kl=values["kl"],
                ce=values["ce"],
                hidden_nmse=values["hidden_nmse"],
                **info,
            )
        if step in cfg["validate_steps"]:
            opt.zero_grad(set_to_none=True)
            assess(teacher, parent, bank, groups, dev, cfg, case, record, step)
    return total
