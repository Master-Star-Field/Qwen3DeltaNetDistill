"""Bounded-memory scoring of the frozen Candidate B confirmation panel.

Only a single approved GPU worker may call main. This module never starts or queues a job.
"""

from __future__ import annotations

import json
import os
from statistics import mean

import candidate_followup as plan
import candidate_plan as cp
import candidate_transfer as base
import numpy as np
from cuda_run import DEVICE
from layout import check
from loop60 import cpu_blocks
from tracking import HERE, now, seal, sha, start, write

PANEL_SHA = "987534e586b144518f779666a8f462f7e622200d404f58dce4a75a45e6dd2562"
PLAN_SHA = "7bcecf7b79ce9b46781e085885d657f03f626105236c1a5c4fc41377697fba9d"
FIELDS = ("kl", "content_kl", "ce", "match", "correct")


def inputs(folder, sizes):
    panel = folder / "confirm-panel.json"
    frozen = folder / "confirm-plan.json"
    check(sha(panel) == PANEL_SHA and sha(frozen) == PLAN_SHA, "wrong protocol")
    protocol = json.loads(frozen.read_bytes())
    check(protocol == plan.specification(sizes, PANEL_SHA), "plan drift")
    for tag in plan.ARMS:
        config = json.loads((folder / (plan.run_name(tag) + ".json")).read_bytes())
        check(config == protocol["configs"][tag], "config drift")
    return json.loads(panel.read_bytes()), protocol["configs"]


def batches(rows):
    """Fixed order and identical batch geometry for every variant, including long inputs."""
    check(len({q["id"] for q in rows}) == len(rows) > 0, "duplicate or empty panel")
    buckets = {}
    for q in rows:
        n = len(q["tokens"])
        check(
            2 <= n <= 3584
            and q["positions"]
            and min(q["positions"]) >= 0
            and max(q["positions"]) < n - 1,
            "invalid positions",
        )
        buckets.setdefault(((n + 127) // 128) * 128, []).append(q)
    for bound in sorted(buckets):
        group = buckets[bound]
        size = min(8, 4096 // bound)
        for i in range(0, len(group), size):
            yield group[i : i + size]


def groups(rows, device=DEVICE):
    import torch

    for batch in batches(rows):
        n = max(len(q["tokens"]) for q in batch) - 1
        ids = torch.zeros(len(batch), n, dtype=torch.long, device=device)
        valid = torch.zeros_like(ids, dtype=torch.bool)
        for i, q in enumerate(batch):
            values = q["tokens"][:-1]
            ids[i, : len(values)] = torch.tensor(values, device=device)
            valid[i, : len(values)] = True
        pos = torch.arange(n, device=device)
        mask = (pos[:, None] >= pos)[None, None] & valid[:, None, None, :]
        yield dict(ids=ids, valid=valid, mask=mask, pos=pos, rows=batch)


def gather(groups_, matrices):
    import torch
    from torch.nn import functional as F

    norm = matrices.bf.get_tensor("norm.weight")
    check(torch.equal(norm, matrices.prev.get_tensor("norm.weight")), "normalizer mismatch")
    weight = 1 + norm.to(DEVICE).float()
    selected = []
    for group in groups_:
        states = group.pop("states")
        for i, r in enumerate(group["rows"]):
            selected.append(states[i, r["positions"]])
    hidden = torch.cat(selected)
    check(tuple(hidden.shape) == (plan.TARGETS, 2560), "coverage")
    return (weight * F.rms_norm(hidden.float(), (2560,), eps=1e-6)).bfloat16()


def score(rows, hidden, table, native=None, chunk=128):
    """Recompute teacher logits in tiles. Retain only final states and tied embeddings."""
    import torch
    from torch.nn import functional as F

    labels = []
    menu = {}
    for q in rows:
        if q["choice"] is not None:
            menu[len(labels)] = q["choice"]
        labels.extend(q["tokens"][p + 1] for p in q["positions"])
    check(len(labels) == len(hidden) > 0 and chunk > 0, "answer coverage")
    y = torch.tensor(labels, dtype=torch.long, device=hidden.device)
    check(int(y.min()) >= 0 and int(y.max()) < len(table), "label range")
    if native is not None:
        check(native[0].shape == hidden.shape and native[1].shape == table.shape, "reference shape")
    arrays = []
    choice_scores = {}
    for j in range(0, len(y), chunk):
        sl = slice(j, j + chunk)
        targets = y[sl]
        lp = F.linear(hidden[sl], table).float().log_softmax(-1)
        if native is None:
            teacher = lp
        else:
            teacher = F.linear(native[0][sl], native[1]).float().log_softmax(-1)
        pred = lp.argmax(-1)
        kl = (teacher.exp() * (teacher - lp)).sum(-1)
        ce = -lp.gather(1, targets.unsqueeze(1)).squeeze(1)
        arrays.append(
            torch.stack(
                [kl, ce, (pred == teacher.argmax(-1)).float(), (pred == targets).float()], dim=1
            ).cpu()
        )
        for index in range(j, j + len(targets)):
            if index in menu:
                opts = menu[index]["all"]
                check(
                    len(opts) == len(set(opts)) >= 2
                    and 0 <= min(opts)
                    and max(opts) < len(table)
                    and menu[index]["positive"] == [labels[index]],
                    "label menu",
                )
                restricted = lp[index - j, opts].double().log_softmax(-1).cpu()
                gold = opts.index(labels[index])
                best = int(restricted.argmax())
                check(bool(torch.isfinite(restricted).all()), "nonfinite choice score")
                choice_scores[index] = dict(
                    gold=gold, pred=best, nll=-float(restricted[gold]), scores=restricted.tolist()
                )
        del lp, teacher
    scores = torch.cat(arrays).double().numpy()
    check(np.isfinite(scores).all() and scores[:, 0].min() > -1e-4, "invalid score")
    out = []
    offset = 0
    content = ~np.isin(labels, (248044, 248046))
    for q in rows:
        n = len(q["positions"])
        block = scores[offset : offset + n]
        keep = content[offset : offset + n]
        check(n > 0 and keep.any(), "empty answer")
        out.append(
            dict(
                uid=q["id"],
                task=q["domain"],
                n=n,
                n_content=int(keep.sum()),
                kl=float(block[:, 0].mean()),
                ce=float(block[:, 1].mean()),
                match=float(block[:, 2].mean()),
                correct=float(block[:, 3].mean()),
                content_kl=float(block[keep, 0].mean()),
                choice=choice_scores.get(offset),
            )
        )
        offset += n
    check(offset == len(y) and len(menu) == len(choice_scores), "incomplete scores")
    metrics = {f"new/{f}": mean(r[f] for r in out) for f in FIELDS}
    if choice_scores:
        metrics["new/choice_accuracy"] = 100 * mean(
            r["gold"] == r["pred"] for r in choice_scores.values()
        )
        metrics["new/choice_nll"] = mean(r["nll"] for r in choice_scores.values())
    return dict(rows=out, metrics=metrics, step=len(out))


def main(dispatch, out):
    import torch
    from safetensors import safe_open

    source = dispatch.parent / "artifacts/annenkov_innovation_sid_test2/exports"
    check(
        DEVICE == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() == 1,
        "allocation",
    )
    check(os.environ["OCC_DISTILL_RUN_NAME"] == plan.run_name(cp.NATIVE), "scheduler label")
    check(
        all(
            (out / plan.run_name(k)).resolve() == out / plan.run_name(k)
            and not (out / plan.run_name(k)).exists()
            for k in plan.ARMS
        ),
        "result conflict",
    )
    torch.set_num_threads(5)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    offset, weights, _ = base.preflight(source)
    sizes = plan.totals(
        weights,
        cp.header(source / "packed.safetensors")[1],
        cp.header(source / "router.safetensors")[1],
    )
    panel, configs = inputs(HERE, sizes)
    parts = list(groups(panel))
    ordered = [r for g in parts for r in g["rows"]]
    check(
        len(ordered) == plan.QUERIES
        and sum(len(r["positions"]) for r in ordered) == plan.TARGETS
        and sum(r["choice"] is not None for r in ordered) == 124,
        "panel budget",
    )
    blocks = cpu_blocks()
    with (
        safe_open(str(source / "bf16.safetensors"), framework="pt", device="cpu") as a,
        safe_open(str(source / "packed.safetensors"), framework="pt", device="cpu") as b,
    ):
        matrices = bank = reference = None
        try:
            for tag in plan.ARMS:
                cfg = configs[tag]
                name = cfg["name"]
                os.environ["OCC_DISTILL_RUN_NAME"] = name
                root = out / name
                root.mkdir(mode=0o700)
                params = dict(
                    variant=tag,
                    panel_sha256=PANEL_SHA,
                    plan_sha256=PLAN_SHA,
                    config_sha256=sha(HERE / (name + ".json")),
                    device=DEVICE,
                    questions=plan.QUERIES,
                    positions=plan.TARGETS,
                    training_steps=0,
                    router_active=False,
                    tensor_bytes_with_router=cfg["bytes"],
                    bf16_sha256=cp.FILES["bf16.safetensors"],
                    packed_sha256=cp.FILES["packed.safetensors"],
                    scan="torch_chunk_gated_delta_rule",
                    reference=cfg["reference"],
                    control=cfg["control"] or "self",
                    full_visits=24,
                )
                exp = start(root, name, params, local=False)
                try:
                    if matrices is None:
                        bank, offsets = base.kbank(source, offset, weights, dispatch)
                        bank_meta = dict(sha256=sha(bank.path), bytes=bank.size, models=sizes)
                        matrices = base.Matrices(a, b, bank, offsets, weights)
                        matrices.mapping.update({k: plan.schedule(k) for k in plan.ARMS})
                    write(root / "quantized.json", bank_meta)
                    table = base.compute(matrices, parts, tag, blocks)
                    hidden = gather(parts, matrices)
                    check((tag == cp.NATIVE) == (reference is None), "reference order")
                    result = score(ordered, hidden, table, reference)
                    if tag == cp.NATIVE:
                        check(
                            result["metrics"]["new/kl"] == 0
                            and result["metrics"]["new/match"] == 1,
                            "self comparison",
                        )
                        reference = (hidden, table)
                    write(root / "results.json", dict(config=cfg, scores=dict(new=result)))
                    step = result["step"]
                    exp.log_metrics(result["metrics"], step=step)
                    exp.log_metric("evaluated_questions", step, step=step)
                    exp.log_metric("tensor_bytes", sizes[tag], step=step)
                    exp.log_metric("probe_complete", 1, step=step)
                    print(now(), "scored new", tag, result["metrics"]["new/kl"], flush=True)
                    del hidden
                finally:
                    exp.end()
                seal(root)
                print("verified", name, flush=True)
        finally:
            if bank is not None:
                bank.close()
