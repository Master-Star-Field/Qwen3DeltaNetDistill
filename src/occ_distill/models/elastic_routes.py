"""Causal request routes. Layer indices always refer to the original OCC stack."""

import math
import random

import torch
import torch.nn.functional as F

from occ_distill.models.train_depth import DepthStudent

# (group, zero-based iteration). Full attention is retained even on a bypass.
SKIPS = {
    "full": (),
    "twenty": ((3, 1), (4, 1), (5, 1), (6, 1)),
    "eighteen": ((2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (6, 2)),
    "sixteen": ((2, 1), (3, 1), (3, 2), (4, 1), (5, 1), (5, 2), (6, 1), (6, 2)),
    "bypass": ((6, 0), (6, 1), (6, 2)),
    "spread": ((3, 1), (5, 1), (6, 1)),
}
MAIN = ("full", "twenty", "eighteen", "sixteen")
DEPTH = {k: 24 - len(v) for k, v in SKIPS.items()}
CASES = {
    "control": ("full",),
    "joint": MAIN,
    "late": MAIN,
    "bypass": ("full", "bypass"),
    "spread": ("full", "spread"),
    "uniform_c": MAIN,
    "budget_c": MAIN,
}


def plan(case, steps, seed):
    if case not in CASES or steps < 12:
        raise ValueError("Invalid training schedule")
    start = steps * 2 // 3 if case == "late" else 0
    schedule = ["twenty"] * start
    rng = random.Random(seed)
    while len(schedule) < steps:
        bucket = list(CASES[case])
        rng.shuffle(bucket)
        schedule.extend(bucket)
    return schedule[:steps]


def features(x, valid, position=0):
    """Streaming sum and final vector over prompt tokens only, on the shared stem."""
    if x.ndim != 3 or x.size(0) != 1 or not 1 <= valid <= x.size(1):
        raise ValueError("A nonempty prefix of one request is required")
    h = F.normalize(x[0, :valid].detach().float(), dim=-1)
    return h.sum(0), h[-1], position + valid


def combine(parts):
    if not parts:
        raise ValueError("Missing request prefix")
    mean = F.normalize(torch.stack([a for a, _, _ in parts]).sum(0), dim=0)
    return torch.cat([mean, parts[-1][1], mean.new_tensor([math.log1p(parts[-1][2]) / 10])])


def router_fit(x, changes, ridge=0.25):
    """Train-only kernel ridge regression of the two risks for each short route."""
    if (
        x.ndim != 2
        or changes.ndim != 3
        or changes.shape[-1] != 2
        or len(x) != len(changes)
        or len(x) < 8
    ):
        raise ValueError("Incomplete router data")
    if not torch.isfinite(x).all() or not torch.isfinite(changes).all() or ridge <= 0:
        raise ValueError("Invalid router examples")
    x = x.double()
    y = changes.double().flatten(1)
    gram = x @ x.T + 1.0
    eye = torch.eye(len(x), dtype=x.dtype, device=x.device)
    inv = torch.linalg.solve(gram + ridge * eye, eye)
    w = inv @ y
    # Analytic leave-one-out residuals. No dev labels tune the safety margin.
    residual = w / inv.diagonal()[:, None]
    margin = torch.quantile(residual, 0.75, dim=0).clamp_min(0)
    return dict(weight=(x.T @ w).float(), bias=w.sum(0).float(), margin=margin.float())


def risks(x, fit):
    raw = x.float() @ fit["weight"] + fit["bias"]
    return (raw + fit["margin"]).reshape(*x.shape[:-1], -1, 2)


def choose(predicted, names, kl_limit=0.02, ce_limit=0.01):
    if names[0] != "full" or predicted.shape != (len(names) - 1, 2):
        raise ValueError("Bad route menu")
    ok = (predicted <= predicted.new_tensor([kl_limit, ce_limit])).all(1) & torch.isfinite(
        predicted
    ).all(1)
    return min(
        ["full"] + [n for n, allowed in zip(names[1:], ok.tolist(), strict=True) if allowed],
        key=DEPTH.get,
    )


class ElasticStudent(DepthStudent):
    def forward(
        self,
        ids,
        valid,
        mask,
        rope,
        state,
        route,
        *,
        capture=False,
        trace=None,
        stem_only=False,
        tail_input=None,
    ):
        from occ_distill.models.blocks import gdn_forward, block_forward

        omitted = SKIPS[route]
        selected = "full" if capture else route
        if stem_only and (
            tail_input is not None or capture or selected != "full" or hasattr(state, "route")
        ):
            raise ValueError("Invalid shared prefill")
        if getattr(state, "route", selected) != selected:
            raise ValueError("Changing routes with a live recurrent cache is unsafe")
        if not stem_only:
            state.route = selected
        weight = self.embedding.weight
        h = (
            F.embedding(ids.to(weight.device), weight).to(torch.bfloat16)
            if tail_input is None
            else tail_input
        )
        outputs, visits = [], {}
        for g, blocks in enumerate(self.groups):
            if g < 2 and tail_input is not None:
                continue
            cell = blocks[0]
            x0 = h
            if selected != "bypass" or g != 6:
                for d in range(3):
                    tag = (g, d)
                    if d:
                        h = torch.lerp(h, x0, cell.input_mix[d - 1].to(h.dtype).tanh())
                    prev = h
                    if tag in SKIPS[selected]:
                        h = self.bank(tag, h, x0)
                    else:
                        h = cell._iterate(h, d, state, valid, gdn_forward)
                    if tag in omitted and route != "bypass":
                        visits[tag] = h.float() - prev.float()
            outputs.append(h)
            h = block_forward(self.attention[g], h, state, valid, mask, rope)
            if trace is not None and g == 1:
                trace.append(h.detach())
            if stem_only and g == 1:
                return h
        expected = {4 * g + d for g in range(8) for d in range(3) if (g, d) not in SKIPS[selected]}
        if set(state.recurrent) != expected:
            raise RuntimeError("Unexpected recurrent cache keys")
        return self.norm(h), outputs, visits
