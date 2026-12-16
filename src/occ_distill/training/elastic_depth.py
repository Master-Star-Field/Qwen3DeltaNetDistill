"""Train at request level. Confirm complete prompts and outputs on all 144 disjoint rows."""

import time
from statistics import mean
from collections import Counter

import torch
import torch.nn.functional as F

from occ_distill.models import train_depth as tied
from occ_distill.models import elastic_routes as routes
from occ_distill.training import network
from occ_distill.training import elastic_suite as common
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit


def allocate(energies, costs, *, budget, low=128, high=384, quantum=32):
    """Greedy marginal weighted reconstruction energy per extra pair of factors."""
    if (
        len(energies) != len(costs)
        or not costs
        or any(v <= 0 for v in costs)
        or any(v < 0 for v in energies)
    ):
        raise ValueError("Invalid allocation weights")
    ranks = [low] * len(costs)
    left = budget - low * sum(costs)
    if left < 0:
        raise ValueError("Infeasible minimum ranks")
    while True:
        valid = [
            i for i, c in enumerate(costs) if c * quantum <= left and ranks[i] + quantum <= high
        ]
        if not valid:
            break
        i = max(valid, key=lambda i: energies[i] / (costs[i] * ranks[i] * (ranks[i] + quantum)))
        ranks[i] += quantum
        left -= costs[i] * quantum
    return ranks


@torch.no_grad()
def compact(teacher, cal, case, record):
    from occ_distill.models import rank_loop as rank
    from occ_distill.models import rank_variants as rv

    with rank.Moments(teacher) as moments:
        network.teacher_cache(teacher, common.prefix(cal[:32]), 512, global_only=True)
    cells, sizes, _ = rv.build(teacher, moments, "C", 8031)
    original = sizes["sides"]
    costs = []
    signal = []
    spec = []
    for g, group in enumerate(cells):
        for j, path in enumerate(rank.PROJECTIONS):
            ids = [4 * g + i for i in range(3)]
            w = [teacher.layers[idx].get_submodule(path).weight for idx in ids]
            e = [moments[idx, path] for idx in ids]
            level = sum(
                ((wi.float() - w[0].float()).square().sum(0) * ei).sum().item()
                for wi, ei in zip(w[1:], e[1:], strict=True)
            )
            signal.append(level)
            costs.append(2 * sum(w[0].shape))
            spec.append((group[0], path, w, e, 8031 + 100 * g + 3 * j))
    widths = allocate(signal, costs, budget=original) if case == "budget_c" else [256] * len(signal)
    for (cell, path, w, e, seed), width in zip(spec, widths, strict=True):
        if width != 256:
            cell.projections[path.split(".")[-1]] = rv.ResidualMap(
                rank.RankMap(w, e, "rms", width, seed), "C"
            )
    sides = sum(v * c for v, c in zip(widths, costs, strict=True))
    estimate = sizes["estimated_bytes"] + 2 * (sides - original)
    if estimate > rank.TARGET or sides > original:
        raise RuntimeError("Storage target violated")
    record["factor_plan"] = dict(
        rank=widths,
        costs=costs,
        energy=signal,
        paths=rank.PROJECTIONS,
        sides=sides,
        estimated_core_bytes=estimate,
        limit=rank.TARGET,
    )
    return cells


def construct(teacher, cal, cfg, case, record):
    if case.endswith("_c"):
        groups = compact(teacher, cal, case, record)
    else:
        groups = common.base.restore(teacher, common.base.resolve_source(cfg, "all"))
    torch.manual_seed(common.SEED)
    model = routes.ElasticStudent(teacher, groups, 64).cuda()
    if any(not p.requires_grad for p in model.parameters()) or any(
        p.requires_grad for p in teacher.parameters()
    ):
        raise RuntimeError("Trainability drift")
    parts = model.parts()
    if case.endswith("_c"):
        # Keep a separate LR for factors. Projection modules use names *.base.{left,right}.
        factors = [
            p
            for n, p in model.groups.named_parameters()
            if ".left." in n or ".right." in n or n.endswith(".gain")
        ]
        ids = {id(p) for p in factors}
        parts["loop"] = [p for p in parts["loop"] if id(p) not in ids]
        parts["factors"] = factors
        estimate = (
            record["factor_plan"]["estimated_core_bytes"]
            + 2 * sum(p.numel() for p in parts["bridge"])
            + 4 * (2 * 2560 + 3) * 6
        )
        if estimate > record["factor_plan"]["limit"]:
            raise RuntimeError("Budget including router exceeded")
        record["factor_plan"]["estimated_with_bridge_router"] = estimate
    trainable = {k: sum(p.numel() for p in ps) for k, ps in parts.items()}
    if sum(trainable.values()) != sum(p.numel() for p in model.parameters()):
        raise ValueError("Missing or repeated optimizer parameters")
    record["trainable"] = trainable
    return model, parts


def step_loss(teacher, model, chunks, route, train, prompt=None):
    from occ_distill.models.blocks import State

    state, reference = State(), State()
    meters = dict(kl=0.0, ce=0.0, hidden_nmse=0.0, state_nmse=0.0, consistency=0.0)
    offset = 0
    total = sum(c.ids.numel() for c in chunks)
    targets = total - 1
    device = model.embedding.weight.device
    pieces = []
    answer_n = 0
    answer_loss = 0.0
    for c in chunks:
        width = c.ids.numel()
        _, valid, mask, rope = network.geometry(teacher, c.ids, offset)
        args = c.ids, valid, mask, rope
        short = route != "full"
        if train and short:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                full, _, updates = model(*args, reference, route, capture=True)
            reference.detach()
        trace = [] if prompt is not None and offset < prompt else None
        with (
            torch.set_grad_enabled(train),
            torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
        ):
            final, states, values = model(*args, state, route, trace=trace)
            if trace:
                pieces.append(routes.features(trace[0], min(width, prompt - offset), offset))
            hidden = torch.stack(
                [
                    network.nmse(h, target.to(device))
                    for h, target in zip(states, c.outputs, strict=True)
                ]
            ).mean()
            recon = match = hidden.new_zeros(())
            if train and short:
                if values:
                    recon = torch.stack(
                        [network.nmse(v, updates[tag]) for tag, v in values.items()]
                    ).mean()
                match = network.nmse(final, full)
            scores, grad, kl, ce = tied.logits_with_tied_head(
                final,
                c.final.to(device),
                model.embedding.weight,
                teacher.embed_tokens.weight,
                c.targets.to(device),
                targets,
            )
            factor = width / total
            aux = factor * (0.1 * hidden + 0.1 * recon + 0.1 * match)
            if train:
                torch.autograd.backward((scores, aux), (grad, None))
            elif c.assistant_targets.any():
                active = c.assistant_targets[0].to(device)
                answer_n += int(c.assistant_targets.sum())
                answer_loss += float(
                    F.cross_entropy(
                        scores[active].float(), c.targets[0].to(device)[active], reduction="sum"
                    )
                )
        state.detach()
        meters["kl"] += kl
        meters["ce"] += ce
        for key, v in (("hidden_nmse", hidden), ("state_nmse", recon), ("consistency", match)):
            meters[key] += float(v.detach()) * factor
        del scores, grad, states, values, final
        offset += width
    if not train:
        del meters["state_nmse"], meters["consistency"]
        if answer_n:
            meters["assistant_ce"] = answer_loss / answer_n
    return meters, routes.combine(pieces).cpu() if pieces else None


@torch.no_grad()
def examine(teacher, model, rows, names, step, log=False):
    collected = {n: [] for n in names}
    vectors = []
    for i, r in enumerate(rows):
        batch = common.chunks(teacher, r)
        prompt = r["assistant"].index(True) if any(r["assistant"]) else len(r["ids"])
        for n in names:
            stats, vector = step_loss(
                teacher, model, batch, n, False, prompt if n == "full" else None
            )
            collected[n].append(stats)
            if vector is not None:
                vectors.append(vector)
        if log and (i + 1) % 32 == 0:
            emit("route_scan", step=step, checked=i + 1, total=len(rows))
    return {k: common.pack(v) for k, v in collected.items()}, torch.stack(vectors)


def risk_labels(summaries, names):
    base = summaries["full"]["rows"]
    return torch.tensor(
        [
            [[summaries[k]["rows"][i][m] - r[m] for m in ("kl", "ce")] for k in names[1:]]
            for i, r in enumerate(base)
        ],
        dtype=torch.float32,
    )


def routed(summaries, names, predicted):
    choices = [routes.choose(cost, names) for cost in predicted]
    result = common.pack([summaries[name]["rows"][i] for i, name in enumerate(choices)])
    result.update(
        choices=choices,
        predictions=predicted.tolist(),
        counts=dict(Counter(choices)),
        mean_passes=mean(routes.DEPTH[name] for name in choices),
    )
    return result


@torch.no_grad()
def adaptive_prefill(teacher, model, ids, names, fit):
    """Run the common stem once, then the selected tail. Preserve caches for decode."""
    from occ_distill.models.blocks import State

    state = State()
    parts = []
    spans = []
    for offset in range(0, len(ids), 512):
        seq = torch.tensor([ids[offset : offset + 512]])
        _, valid, mask, rope = network.geometry(teacher, seq, offset)
        h = model(seq, valid, mask, rope, state, "full", stem_only=True)
        parts.append(routes.features(h, seq.numel(), offset))
        spans.append((seq, h, offset))
    selected = routes.choose(routes.risks(routes.combine(parts), fit), names)
    for seq, h, offset in spans:
        _, valid, mask, rope = network.geometry(teacher, seq, offset)
        final, _, _ = model(seq, valid, mask, rope, state, selected, tail_input=h)
    return final, selected, state


@torch.no_grad()
def timing(teacher, model, r, menu, fit, step):
    from occ_distill.models.blocks import State

    prompt = r["ids"][: min(512, r["assistant"].index(True))]
    output = {}
    device = model.embedding.weight.device
    params = {k: v.to(device) for k, v in fit.items()} if fit else None
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        for name in list(menu) + (["router"] if fit else []):
            latency = []
            startup = []
            chosen = []
            for _ in range(3):
                torch.cuda.synchronize()
                start = time.monotonic()
                if name == "router":
                    final, selected, state = adaptive_prefill(teacher, model, prompt, menu, params)
                else:
                    selected = name
                    state = State()
                    ids = torch.tensor([prompt])
                    _, valid, mask, rope = network.geometry(teacher, ids, 0)
                    final, _, _ = model(ids, valid, mask, rope, state, selected)
                chosen.append(selected)
                token = F.linear(final[:, -1], model.embedding.weight).argmax(-1, keepdim=True)
                torch.cuda.synchronize()
                now = time.monotonic()
                startup.append((now - start) * 1000)
                for i in range(16):
                    _, valid, mask, rope = network.geometry(teacher, token, len(prompt) + i)
                    h, _, _ = model(token, valid, mask, rope, state, selected)
                    token = F.linear(h[:, -1], model.embedding.weight).argmax(-1, keepdim=True)
                torch.cuda.synchronize()
                latency.append((time.monotonic() - now) * 1000 / 16)
            if len(set(chosen)) != 1:
                raise RuntimeError("Nondeterministic inference route")
            output[name] = dict(
                prompt=len(prompt),
                route=chosen[0],
                ttft_ms=mean(startup[1:]),
                ms_per_token=mean(latency[1:]),
                tokens_sec=1000 / mean(latency[1:]),
                repeats=2,
                decode=16,
                batch=1,
            )
            emit("latency_" + name, step=step, **output[name])
    return output


def metrics(values):
    out = dict(values["scores"])
    ce = [r["assistant_ce"] for r in values["rows"] if "assistant_ce" in r]
    if ce:
        out["assistant_ce"] = mean(ce)
    return out


@torch.no_grad()
def evaluation(teacher, model, dev, cal, cfg, case, record, step):
    model.eval()
    final = step == common.STEPS
    menu = routes.CASES[case]
    if case == "control":
        menu = tuple(routes.SKIPS)
    fit = {}
    if final and case != "control":
        cal_scores, x = examine(teacher, model, cal, menu, step, log=True)
        costs = risk_labels(cal_scores, menu)
        fit = routes.router_fit(x, costs)
        record["router"] = dict(
            menu=list(menu),
            calibration=len(x),
            method="prompt-kernel-ridge-loo-p75",
            calibration_risks=costs.tolist(),
            margin=fit["margin"].tolist(),
        )
    rows = dev if final else common.prefix(common.stratified(dev, 24, 2191))
    out, x = examine(teacher, model, rows, menu, step, log=final)
    if fit:
        out["router"] = routed(out, menu, routes.risks(x, fit))
    baseline = out["full"]["scores"]
    for k, item in out.items():
        scores = metrics(item)
        passes = item["mean_passes"] if k == "router" else routes.DEPTH[k]
        kl = scores["kl"] - baseline["kl"]
        ce = scores["ce"] - baseline["ce"]
        item.update(
            delta_kl=kl,
            delta_ce=ce,
            passes=passes,
            qualified=kl <= cfg["elastic"]["kl_margin"] and ce <= cfg["elastic"]["ce_margin"],
        )
        emit(
            ("confirm_" if final else "screen_") + k,
            step=step,
            examples=len(rows),
            passes=passes,
            delta_kl=kl,
            delta_ce=ce,
            **scores,
        )
    record["results"][str(step)] = out
    record.setdefault("splits", {})[str(step)] = dict(records=len(rows), full_context=final)
    if final:
        record["checkpoint_bytes"] = common.save(model, case, fit)
        record["timing"] = timing(
            teacher,
            model,
            next(r for r in dev if r["assistant"].index(True) >= 512),
            menu,
            fit,
            step,
        )
    atomic_json(ROOT / "runs/probe-results.json", record)
    model.train()


def run(teacher, train, dev, cal, cfg, case, record):
    model, parts = construct(teacher, cal, cfg, case, record)
    rates = cfg["elastic"]["learning_rates"]
    if parts.keys() != rates.keys():
        raise ValueError("Incomplete optimizer")
    opt = torch.optim.AdamW(
        [dict(params=p, lr=rates[k], label=k) for k, p in parts.items()], fused=True, weight_decay=0
    )
    schedule = routes.plan(case, common.STEPS, common.SEED)
    record.update(schedule=dict(Counter(schedule)), menus=routes.SKIPS)
    evaluation(teacher, model, dev, cal, cfg, case, record, 0)
    started = time.monotonic()
    total = 0
    steps_seen = Counter()
    for step, r, ratio in common.steps(train):
        name = schedule[step - 1]
        steps_seen[name] += 1
        opt.zero_grad(set_to_none=True)
        for group in opt.param_groups:
            group["lr"] = rates[group["label"]] * ratio
        vals, _ = step_loss(teacher, model, common.chunks(teacher, r), name, True)
        if step == 1:
            tied.verify_grads(parts, name not in ("full", "bypass"))
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        total += len(r["ids"])
        if step == 1 or step % 16 == 0 or step == common.STEPS:
            emit(
                "elastic_fit",
                step=step,
                model=name,
                passes=routes.DEPTH[name],
                grad_norm=float(norm),
                tokens_seen=total,
                tokens_sec=total / (time.monotonic() - started),
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                **vals,
            )
        if step in cfg["validate_steps"]:
            opt.zero_grad(set_to_none=True)
            record["trained"] = dict(steps_seen)
            evaluation(teacher, model, dev, cal, cfg, case, record, step)
    if Counter(schedule) != steps_seen:
        raise RuntimeError("Schedule drift")
    return total
