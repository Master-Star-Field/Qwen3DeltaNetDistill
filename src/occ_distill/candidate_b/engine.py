"""Teacher once per chunk, two sequential student backwards, one optimizer step."""

from types import SimpleNamespace
from functools import partial
from contextlib import contextmanager
from collections import defaultdict

import torch

from .data import collate, denominators, microbatches
from .model import Student
from .protocol import lr_factor, short_fraction
from .objective import project, auxiliary, logits_loss


def amp(device):
    return torch.autocast(
        device_type=torch.device(device).type,
        dtype=torch.bfloat16,
        enabled=torch.device(device).type == "cuda",
        cache_enabled=False,
    )


def add(acc, metrics, prefix=""):
    for k, v in metrics.items():
        acc[prefix + k] = acc[prefix + k] + v


@contextmanager
def trace_mlp(teacher):
    """Teacher outputs after SwiGLU and down projection, before the residual."""
    traces = {}

    def observe(key, layer, args, y):
        traces[key] = y.detach()

    hooks = []
    try:
        for i, layer in enumerate(teacher.layers):
            if i % 4 != 3:
                hooks.append(layer.mlp.register_forward_hook(partial(observe, divmod(i, 4))))
        yield traces
    finally:
        for h in hooks:
            h.remove()


@torch.no_grad()
def teacher_step(teacher, state, batch, traces=None):
    from occ_distill.models.blocks import block_forward, masks_and_rope

    h, valid, mask, rope = masks_and_rope(teacher, batch["ids"], batch["lengths"], batch["offset"])
    hidden = {}
    for i, layer in enumerate(teacher.layers):
        h = block_forward(layer, h, state, valid, mask, rope)
        if traces is not None and i % 4 == 2:
            hidden[i // 4] = h
    if traces is not None and len(traces) != 24:
        raise RuntimeError("missing teacher FFN outputs")
    truth = SimpleNamespace(last=teacher.norm(h), hidden=hidden, ffn=traces)
    return truth, valid, mask, rope


@torch.no_grad()
def initialize(teacher, corpus, c):
    from occ_distill.models.blocks import State
    from occ_distill.models.rank_loop import Moments

    device = teacher.embed_tokens.weight.device
    seen = 0
    with Moments(teacher) as moments, amp(device):
        for tokens in corpus.init_stream():
            state = State()
            ids = torch.tensor(tokens.astype("int64"), device=device).unsqueeze(0)
            lengths = torch.tensor([ids.size(1)], device=device)
            for left in range(0, ids.size(1), c["chunk_tokens"]):
                b = dict(ids=ids[:, left : left + c["chunk_tokens"]], lengths=lengths, offset=left)
                teacher_step(teacher, state, b)
            seen += ids.size(1)
    if seen != c["calibration_tokens"] or len(moments) != 144:
        raise ValueError("unexpected moment coverage")
    return Student(teacher, moments, c["seed"])


def optimizer(student, c):
    groups = []
    for key, params in student.parts().items():
        peak = c["optimizer"]["peak_lr"][key]
        if not params or any(not x.requires_grad or x.dtype != torch.float32 for x in params):
            raise ValueError("all six parameter families must be trainable FP32")
        groups.append(dict(params=params, lr=peak, peak=peak, name=key))
    if sum(len(g["params"]) for g in groups) != len(list(student.parameters())):
        raise ValueError("optimizer does not cover entire student")
    return torch.optim.AdamW(
        groups,
        betas=tuple(c["optimizer"]["betas"]),
        weight_decay=c["optimizer"]["weight_decay"],
        fused=next(student.parameters()).is_cuda,
    )


def backward_branch(
    student,
    batch,
    teacher,
    truth,
    teacher_scores,
    valid,
    mask,
    rope,
    state,
    route,
    counts,
    loss,
    weight,
    full=None,
):
    out = student(batch["ids"], valid, mask, rope, state, route, observations=True)
    logits = project(out.last, student.embedding.weight)
    peer = None if full is None else full[0]
    grad, scores = logits_loss(logits, teacher_scores, batch, valid, counts, loss, peer)
    aux, extra = auxiliary(
        out,
        teacher,
        state,
        truth,
        valid,
        loss,
        batch["valid_n"] / counts[0],
        None if full is None else full[1],
        route,
    )
    scores.update(extra)
    scores["objective"] = scores["objective"] + aux.detach()
    torch.autograd.backward((logits, aux * weight), (grad.mul_(weight), None))
    state.detach()
    # No graph and no second copy of the weights pass from full to short.
    snapshot = (
        None
        if full is not None
        else (logits.detach(), {g: h.detach() for g, h in out.hidden.items()})
    )
    return scores, snapshot


def update(teacher, student, opt, corpus, unit, c, route):
    from occ_distill.models.blocks import State

    if not route or unit["partition"] != "train":
        raise ValueError("training requires a forced short path and train-only data")
    step = unit["step"]
    device = student.embedding.weight.device
    student.train()
    counts = denominators(unit)
    ratio = short_fraction(step, c["loss"])
    full_weight = 1 / (1 + ratio)
    opt.zero_grad(set_to_none=True)
    metrics = defaultdict(float)
    for group in opt.param_groups:
        group["lr"] = group["peak"] * lr_factor(step, c)
        metrics["lr/" + group["name"]] = group["lr"]
    with trace_mlp(teacher) as traces:
        for rows in microbatches(unit, c):
            truth, normal, short = State(), State(), State()
            for batch in collate(corpus, rows, device, c["chunk_tokens"]):
                with amp(device):
                    ref, valid, mask, rope = teacher_step(teacher, truth, batch, traces)
                    with torch.no_grad():
                        scores = project(ref.last, teacher.embed_tokens.weight)
                    values, snapshot = backward_branch(
                        student,
                        batch,
                        ref,
                        truth,
                        scores,
                        valid,
                        mask,
                        rope,
                        normal,
                        (),
                        counts,
                        c["loss"],
                        full_weight,
                    )
                    add(metrics, values, "full/")
                    shortened, _ = backward_branch(
                        student,
                        batch,
                        ref,
                        truth,
                        scores,
                        valid,
                        mask,
                        rope,
                        short,
                        route,
                        counts,
                        c["loss"],
                        1 - full_weight,
                        snapshot,
                    )
                    add(metrics, shortened, "short/")
                    del scores, snapshot, ref, mask, rope
    norm = torch.nn.utils.clip_grad_norm_(
        student.parameters(), c["optimizer"]["clip_norm"], error_if_nonfinite=True
    )
    opt.step()
    metrics["loss"] = (metrics["full/objective"] + ratio * metrics["short/objective"]) * full_weight
    metrics["grad_norm"] = norm.detach()
    metrics["short_weight"] = ratio
    metrics["visits"] = 24 - len(route)
    return as_numbers(metrics)


def as_numbers(stats):
    result = {}
    names = [name for name, v in stats.items() if isinstance(v, torch.Tensor)]
    if names:
        values = torch.stack([stats[name].detach().float() for name in names])
        if not torch.isfinite(values).all():
            raise FloatingPointError("nonfinite statistics")
        result.update(zip(names, values.cpu().tolist(), strict=True))
    result.update({k: float(v) for k, v in stats.items() if k not in result})
    return result


@torch.inference_mode()
def measure(teacher, student, corpus, unit, c, routes):
    """Paired, frozen, teacher-forced costs. Only prompt states feed the router."""
    from occ_distill.models.blocks import State

    from .routing import Prefix

    if (
        unit["partition"] == "train"
        or len(unit["rows"]) != 1
        or len(set(routes)) != len(routes)
        or () not in routes
    ):
        raise ValueError("use one held-out request and include the full path")
    row = unit["rows"][0]
    device = student.embedding.weight.device
    counts = denominators(unit)
    truth = State()
    states = {m: State() for m in routes}
    totals = {m: defaultdict(float) for m in routes}
    prefix = Prefix(row["a"][0][0])
    student.eval()
    with amp(device):
        for b in collate(corpus, [row], device, c["eval_chunk"]):
            ref, valid, mask, rope = teacher_step(teacher, truth, b)
            teacher_scores = project(ref.last, teacher.embed_tokens.weight)
            for route in routes:
                v = student(b["ids"], valid, mask, rope, states[route], route, features=not route)
                if not route:
                    prefix.add(v.early)
                scores = project(v.last, student.embedding.weight)
                _, items = logits_loss(
                    scores, teacher_scores, b, valid, counts, c["loss"], backward=False, tile=128
                )
                add(totals[route], items)
                del scores, v
            del ref, teacher_scores
    return prefix.value().cpu(), {m: as_numbers(v) for m, v in totals.items()}
