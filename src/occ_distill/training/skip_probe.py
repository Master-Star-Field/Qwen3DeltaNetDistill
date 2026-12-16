"""Train depth-adaptive skip recovery on #26 with three matched treatment arms."""

import gc
import math
import time
import argparse
from pathlib import Path
from statistics import mean

import torch

from occ_distill.models import skip_rank as skip
from occ_distill.runtime import tracking
from occ_distill.training import network
from occ_distill.training import rank_probe as probe
from occ_distill.training import group_probe as base
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit

PLAN = dict(
    seed=8123,
    depths=[1, 2],
    rank=64,
    width=2560,
    epochs=1,
    count=256,
    dev=19,
    prefix=512,
    neighbors=5,
    route_tokens=16,
    calibration=32,
    weights={"kl": 0.0, "state": 0.3, "scale": 0.3},
    clip=1.0,
    lr=0.002,
    kl_margin=0.02,
    ce_margin=0.01,
)
METRICS = ("kl", "ce", "state_nmse")


def validate(cfg):
    origin = cfg["subset_probe"]["sources"]["all"]
    if (
        cfg["skip_training"] != PLAN
        or cfg["active_groups"] != list(range(8))
        or origin["training.pt"]
        != "5e79f84c1cf526f2e80cc98f22e0c58c491a847090de390448bb85257c5817cb"
        or cfg["chunk_tokens"] != 512
        or cfg["logit_tile"] != 64
    ):
        raise ValueError("Unpinned skipping protocol")


def forward(teacher, groups, chunk, route, bank, *, weight=0.0, train=False, measure=True):
    from occ_distill.models.blocks import State, gdn_forward

    if train and (route not in skip.ROUTES or bank is None or not measure):
        raise ValueError("No trainable skipped visit")
    state = State()
    with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16):
        hidden, valid, mask, rope = network.geometry(teacher, chunk.ids, 0)
        error = None
        for g in range(8):
            if route is not None and g == route[0]:
                hidden, error = skip.visit(
                    groups[g][0],
                    hidden,
                    state,
                    valid,
                    gdn_forward,
                    route,
                    bank,
                    measure=measure,
                    reference_state=State() if measure else None,
                )
            else:
                hidden = network.replacement(teacher, groups, g, hidden, state, valid)
            hidden = network.attention(teacher, g, hidden, state, valid, mask, rope)
        final = teacher.norm(hidden)
        # The prompt can route a complete request. Exclude all observed targets.
        start = PLAN["route_tokens"] - 1
        n = chunk.targets.numel() - start
        final = final[:, start:]
        kl, ce, _, grad = network.logits_losses(
            final,
            chunk.final[:, start:].cuda(),
            teacher.embed_tokens.weight,
            chunk.targets[:, start:].cuda(),
            64,
            1 / n,
            train,
            analytic_gradient=True,
        )
        if train:
            if weight:
                torch.autograd.backward((final, error), (grad, error.new_tensor(weight)))
            else:
                final.backward(grad)
        if route is not None and (
            4 * route[0] + route[1] in state.recurrent or len(state.recurrent) != 23
        ):
            raise RuntimeError("Skipped memory was written")
        err = float(error.detach()) if error is not None else None
        values = dict(kl=kl / n, ce=ce / n, state_nmse=err)
        if not all(math.isfinite(x) for x in values.values() if x is not None):
            raise FloatingPointError("Non-finite depth metric")
        return values


def reduce(rows):
    return {k: mean(r[k] for r in rows) for k in METRICS if rows[0][k] is not None}


@torch.no_grad()
def all_routes(teacher, groups, cache, bank, *, measure=True):
    return [
        [forward(teacher, groups, chunks[0], route, bank, measure=measure) for route in skip.ROUTES]
        for chunks in cache
    ]


def select(matrix, routes):
    if len(routes) != len(matrix) or any(type(i) is not int or i not in range(16) for i in routes):
        raise ValueError("Missing or invalid routes")
    return [row[i] for row, i in zip(matrix, routes, strict=True)]


def features(teacher, cache):
    # The policy is selected once, after receiving the 16 leading prompt tokens.
    values = []
    for chunks in cache:
        chunk = chunks[0]
        ids = chunk.ids[0, : PLAN["route_tokens"]]
        if chunk.assistant_targets[0, : len(ids) - 1].any():
            raise ValueError("Answer tokens cannot route requests")
        values.append(teacher.embed_tokens(ids.cuda()).float().mean(0))
    return torch.stack(values).cpu()


def fit(teacher, groups, cache, mode, offset):
    torch.manual_seed(PLAN["seed"])
    bank = skip.SkipBank(PLAN["width"], PLAN["rank"], mode).cuda()
    opt = torch.optim.AdamW(bank.parameters(), lr=PLAN["lr"], weight_decay=0)
    history = []
    indices = probe.order(len(cache), 0, PLAN["seed"])
    routes = skip.schedule(len(cache), PLAN["seed"] + 1)
    for t, (i, route) in enumerate(zip(indices, routes, strict=True), start=1):
        opt.zero_grad(set_to_none=True)
        values = forward(
            teacher, groups, cache[i][0], route, bank, weight=PLAN["weights"][mode], train=True
        )
        norm = torch.nn.utils.clip_grad_norm_(
            bank.parameters(), PLAN["clip"], error_if_nonfinite=True
        )
        opt.step()
        history.append(dict(step=t, route=route, row=i, norm=float(norm), **values))
        if t % 16 == 0:
            emit(
                "depth_fit",
                step=offset + t,
                arm_step=t,
                model=mode,
                objective=mean(
                    r["kl"] + PLAN["weights"][mode] * r["state_nmse"] for r in history[-16:]
                ),
                **reduce(history[-16:]),
            )
    return bank.eval().requires_grad_(False), history


def summarize(matrix):
    return dict(
        scores=reduce([item for row in matrix for item in row]),
        by_route=[reduce([row[j] for row in matrix]) for j in range(len(skip.ROUTES))],
        rows=matrix,
    )


def run(cfg):
    from occ_distill.data.prepare import load_records

    validate(cfg)
    teacher, sample, clean, plan = probe.prepare(cfg)
    groups = base.restore(teacher, base.resolve_source(cfg, "all"))
    prefix = [
        dict(r, ids=r["ids"][:512], assistant=r["assistant"][:512]) for r in load_records("train")
    ]
    if len(prefix) != PLAN["count"] or any(len(r["ids"]) < 2 for r in prefix):
        raise ValueError("Expected 256 nonempty distinct train prefixes")
    start = time.monotonic()

    def cache(rows):
        return network.teacher_cache(teacher, rows, 512, global_only=True)

    train, dev = cache(prefix), cache(clean)
    out = ROOT / "runs/probe-results.json"
    full = [forward(teacher, groups, v[0], None, None) for v in dev]
    results = {"full": dict(scores=reduce(full), rows=full)}
    emit("depth_dev", step=0, model="full", **results["full"]["scores"])
    data = dict(
        gpu=torch.cuda.get_device_name(),
        sample=plan,
        results=results,
        routes=skip.ROUTES,
        train_tokens=sum(len(r["ids"]) for r in prefix),
        record_ids=[row["record_id"] for row in clean],
        dev_tokens=sum(len(row["ids"]) for row in clean),
    )
    total = 0
    for mode in ("skip", *skip.ARMS):
        bank, history = None, []
        if mode != "skip":
            bank, history = fit(teacher, groups, train, mode, total)
            total += len(history)
            probe.save(bank, mode, {"architecture": PLAN, "source": "#26"}, len(history))
        if mode == "state":
            sample_ids = {r["record_id"] for r in sample}
            cal = [
                v
                for r, v in zip(prefix, train, strict=True)
                if r["record_id"] in sample_ids and not any(r["assistant"][: PLAN["route_tokens"]])
            ]
            if not 31 <= len(cal) <= 32:
                raise ValueError("Unexpected calibration")
            costs = all_routes(teacher, groups, cal, bank, measure=False)
            choices = skip.fit_routes(
                features(teacher, cal),
                torch.tensor([[v["kl"] for v in row] for row in costs]),
                features(teacher, dev),
                neighbors=PLAN["neighbors"],
            )
            data["route_calibration"] = dict(train=costs, choices=choices)
            del cal
        matrix = all_routes(teacher, groups, dev, bank)
        stats = summarize(matrix)
        emit("depth_dev", step=total, arm_step=len(history), model=mode, **stats["scores"])
        results[mode] = dict(
            **stats,
            history=history,
            bridge_parameters=sum(p.numel() for p in bank.parameters()) if bank else 0,
        )
        atomic_json(out, data)
        del bank
        gc.collect()
        torch.cuda.empty_cache()
    for name, picks in data["route_calibration"]["choices"].items():
        for arm in ("skip", *skip.ARMS):
            chosen = select(results[arm]["rows"], picks)
            results[arm][name] = dict(scores=reduce(chosen), rows=chosen)
    data["seconds"] = time.monotonic() - start
    if total != 768:
        raise ValueError("Incomplete depth-training plan")
    atomic_json(out, data)
    emit("probe_complete", step=total, models=5, examples=len(dev), passes=23)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    args = parser.parse_args()
    tracking.start("depth-training")
    try:
        run(base.read(args.profile))
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
