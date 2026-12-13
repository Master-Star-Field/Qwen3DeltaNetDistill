"""Two causal early exits. Every saved visit omits both GDN and FFN.

Sequence exit latches after a prefix. Token exit predicts local change from
the first two visits. Only retained positions write the third memory bank.
There is no inter-row state sharing and no gate look-ahead.
"""

from types import MethodType, SimpleNamespace

import torch

from occ_distill.models.loop_delta import DEFAULT_SCHEDULE, LoopDeltaDecoder
from occ_distill.evaluation.lowbit_calibration import SPEC, split_prompts

PREFIX = 16
GROUP = 6
KEEP_PLAN = dict(
    groups=[GROUP],
    arms=["Loop", "Packed"],
    graph=False,
    quantile=0.33,
    prefix=PREFIX,
    visits=[0, 1, 2],
    calibration="train-first64",
    state="retained-only",
)
PLANS = {name: dict(KEEP_PLAN, method=name) for name in ("sequence", "token")}


def ratio(first, second):
    return (second.float() - first.float()).square().mean(-1) / first.float().square().mean(
        -1
    ).clamp_min(1e-12)


def features(x, first, second):
    u = first.float() - x.float()
    v = second.float() - first.float()
    a = u.square().mean(-1).clamp_min(1e-12)
    b = v.square().mean(-1).clamp_min(1e-12)
    c = first.float().square().mean(-1).clamp_min(1e-12)
    return torch.stack(
        [c.log(), (a / c).log(), (b / c).log(), (u * v).mean(-1) / (a * b).sqrt()], dim=-1
    )


def fit(rows, method):
    """The held-out calibration split never contributes to the fitted threshold."""
    if method == "sequence":
        scores = torch.stack([q[:PREFIX].mean() for q, _, _ in rows if len(q) >= PREFIX])
        if len(scores) < 2:
            raise ValueError("Insufficient long prefixes")
        params = {}
    elif method == "token":
        x = torch.cat([v for _, v, _ in rows]).double()
        y = torch.cat([v for _, _, v in rows]).double().clamp_min(1e-12).log()
        m = x.mean(0)
        scale = x.std(0).clamp_min(1e-6)
        z = (x - m) / scale
        w = torch.linalg.solve(
            z.T @ z + torch.eye(x.shape[1], device=z.device, dtype=z.dtype), z.T @ (y - y.mean())
        )
        coeff = (w / scale).float()
        bias = (y.mean() - (w / scale) @ m).float()
        scores = (x.float() * coeff).sum(-1) + bias
        params = dict(coefficient=coeff.tolist(), bias=bias.item())
    else:
        raise ValueError("Unknown gate")
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite gate")
    return dict(
        method=method,
        threshold=torch.quantile(scores.float(), KEEP_PLAN["quantile"]).item(),
        **params,
    )


def assess(rows, rule):
    skipped, kept = [], []
    for q, x, y in rows:
        if rule["method"] == "sequence":
            mask = torch.zeros_like(q, dtype=torch.bool)
            if len(q) >= PREFIX:
                mask[PREFIX - 1 :] = q[:PREFIX].mean() <= rule["threshold"]
        else:
            mask = (x * x.new_tensor(rule["coefficient"])).sum(-1) + rule["bias"] <= rule[
                "threshold"
            ]
        skipped.append(y[mask])
        kept.append(y[~mask])
    a, b = torch.cat(skipped), torch.cat(kept)
    return dict(
        skipped=len(a),
        total=len(a) + len(b),
        skip_mean_delta=a.mean().item() if len(a) else None,
        keep_mean_delta=b.mean().item() if len(b) else None,
    )


def target(engine):
    cell = engine.model.layers[2 * GROUP]
    if (
        not isinstance(cell, LoopDeltaDecoder)
        or cell.training
        or cell.layer_idx != 4 * GROUP
        or tuple(cell.schedule) != DEFAULT_SCHEDULE
        or any(k in vars(cell) for k in ("_iterate", "loop"))
    ):
        raise ValueError("Expected unmodified G6")
    return cell


@torch.inference_mode()
def calibrate(engine, tk, plan, folder):
    train, held = split_prompts(folder)
    cell = target(engine)
    iterate = cell._iterate
    parts = []

    def observe(hidden, depth, cache, valid, scan):
        if depth == 0:
            parts.append(hidden)
        if depth + 1 != len(parts):
            raise ValueError("Wrong depth order")
        out = iterate(hidden, depth, cache, valid, scan)
        parts.append(out)
        return out

    def data(prompts):
        rows = []
        for prompt in prompts:
            parts.clear()
            engine.prefill([prompt], 1, tk.pad_token_id, chunk=256)
            x, a, b, c = parts
            if x.shape != (1, len(prompt), 2560):
                raise ValueError("Unexpected training prefix")
            rows.append(tuple(v[0].cpu() for v in (ratio(a, b), features(x, a, b), ratio(b, c))))
        return rows

    try:
        cell._iterate = observe
        ref = data(train)
        rule = fit(ref, plan["method"])
        check = data(held)
    finally:
        del cell._iterate
    return dict(rule=rule, train=assess(ref, rule), check=assess(check, rule), spec=SPEC)


class Gate:
    """State belongs to a single invocation of inference, reset at every prefill."""

    def __init__(self, rule, device):
        self.method = rule["method"]
        self.threshold = rule["threshold"]
        if self.method == "token":
            self.coef = torch.tensor(rule["coefficient"], device=device, dtype=torch.float32)
            self.bias = rule["bias"]
        elif self.method != "sequence":
            raise ValueError("Unregistered depth rule")
        self.device = device
        self.reset()

    def reset(self):
        self.counters = torch.zeros(2, 2, dtype=torch.int64, device=self.device)
        self.seen = self.total = None

    def choose(self, x, first, second, valid, cache):
        if self.method == "token":
            score = (features(x, first, second) * self.coef).sum(-1) + self.bias
            skip = valid & (score <= self.threshold)
        else:
            if not cache.decode and cache.offset == 0:
                self.seen = torch.zeros_like(valid[:, 0], dtype=torch.long)
                self.total = torch.zeros_like(valid[:, 0], dtype=torch.float32)
            if self.seen is None or len(self.seen) != len(valid):
                raise ValueError("Missing prefix state")
            counts = valid.long().cumsum(-1) + self.seen[:, None]
            v = torch.where(valid & (counts <= PREFIX), ratio(first, second), 0.0)
            running = v.cumsum(-1) + self.total[:, None]
            self.total = running[:, -1].clone()
            self.seen = counts[:, -1].clone()
            skip = valid & (counts >= PREFIX) & (running <= PREFIX * self.threshold)
        self.counters[int(cache.decode)].add_(torch.stack([valid.sum(), skip.sum()]))
        return skip

    def summary(self):
        (p, a), (d, b) = self.counters.tolist()
        if p + d == 0:
            raise ValueError("No depth choices")
        return dict(
            prefill_valid=p,
            decode_valid=d,
            prefill_skips=a,
            decode_skips=b,
            skip_fraction=(a + b) / (p + d),
            g6_mean_visits=3 - (a + b) / (p + d),
            network_mean_visits=3 - (a + b) / (8 * (p + d)),
        )


def subscan(cell, h, cache, rows, scan):
    """Run physically compacted streams and copy back just the selected memory rows."""
    index = cell.layer_idx + 2
    state = SimpleNamespace(decode=cache.decode, offset=cache.offset)
    for field in ("conv", "recurrent"):
        setattr(state, field, {index: getattr(cache, field)[index].index_select(0, rows)})
    y = cell._iterate(h, 2, state, None, scan)
    for field in ("conv", "recurrent"):
        getattr(cache, field)[index].index_copy_(0, rows, getattr(state, field)[index])
    return y


def third(cell, h, original, cache, valid, scan, skip):
    """Advance visit 3 on retained tokens, preserving causal order within each row."""
    if not skip.any().item():
        return cell._iterate(h, 2, cache, valid, scan)
    keep = valid & ~skip
    if not keep.any().item():
        return original
    out = original.clone()
    if keep.shape[1] == 1:
        rows = torch.nonzero(keep[:, 0], as_tuple=True)[0]
        out.index_copy_(0, rows, subscan(cell, h.index_select(0, rows), cache, rows, scan))
    else:
        # Prefill can have different retained lengths. Never pad a live GDN history.
        for i, row in enumerate(keep):
            cols = torch.nonzero(row, as_tuple=True)[0]
            if not cols.numel():
                continue
            indices = torch.tensor([i], device=h.device, dtype=torch.long)
            compact = h[i : i + 1].index_select(1, cols)
            y = subscan(cell, compact, cache, indices, scan)
            out[i : i + 1].index_copy_(1, cols, y)
    return out


def routed(cell, x, cache, valid, scan, gate):
    if valid is None or valid.shape != x.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("Need a true causal position mask")
    first = cell._iterate(x, 0, cache, valid, scan)
    a, b = cell.input_mix.to(first.dtype).tanh().unbind()
    second = cell._iterate(torch.lerp(first, x, a), 1, cache, valid, scan)
    skip = gate.choose(x, first, second, valid, cache)
    return third(cell, torch.lerp(second, x, b), second, cache, valid, scan, skip)


def eager_step(self, ids, graph=True):
    return type(self).step(self, ids, graph=False)


def configure(engine, plan, routing, *, active):
    """Variable row counts require eager decode. Disable graphs in both matched arms."""
    if (
        plan != PLANS[plan["method"]]
        or routing["rule"]["method"] != plan["method"]
        or engine.graph is not None
    ):
        raise ValueError("Mismatched route")
    cell = target(engine)
    engine.capture = lambda: None
    engine.step = MethodType(eager_step, engine)
    if not active:
        return None
    gate = Gate(routing["rule"], cell.input_mix.device)

    def loop(self, hidden, cache, valid, scan):
        return routed(self, hidden, cache, valid, scan, gate)

    cell.loop = MethodType(loop, cell)
    return gate
