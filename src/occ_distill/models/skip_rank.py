"""Causal recovery for a skipped *entire* visit, with train-only routing.

A route is fixed per request. No hidden target, future token or unused recurrent state
is read on the short inference path. A full reference is computed only to score loss.
"""

import random
from itertools import product

import torch
import torch.nn.functional as F
from torch import nn

ROUTES = tuple(product(range(8), (1, 2)))
ARMS = ("kl", "state", "scale")


def schedule(count, seed):
    """Stratified random draw without replacement in cycles of 16."""
    if count < 1 or count % len(ROUTES):
        raise ValueError("Need whole route cycles")
    gen = random.Random(seed)
    out = []
    for _ in range(count // len(ROUTES)):
        out.extend(gen.sample(ROUTES, len(ROUTES)))
    return out


class Predict(nn.Module):
    def __init__(self, width, rank, kind):
        super().__init__()
        if kind not in ARMS or not 1 <= rank <= width:
            raise ValueError("Unexpected bridge")
        self.kind = kind
        self.mix = nn.Parameter(torch.zeros(width))
        self.diagonal = nn.Parameter(torch.zeros(width))
        self.bias = nn.Parameter(torch.zeros(width))
        if kind != "scale":
            self.left = nn.Linear(width, rank, bias=False)
            self.right = nn.Linear(rank, width, bias=False)
            nn.init.zeros_(self.right.weight)

    def forward(self, x, source):
        y = (
            x
            + self.mix.to(x.dtype) * (x - source)
            + self.diagonal.to(x.dtype) * x
            + self.bias.to(x.dtype)
        )
        if self.kind != "scale":
            unit = F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6).to(x.dtype)
            norm = x.float().square().mean(-1, keepdim=True).clamp_min(1e-6).sqrt().to(x.dtype)
            y = y + self.right(F.silu(self.left(unit))) * norm
        return y


class SkipBank(nn.Module):
    def __init__(self, width, rank, kind):
        super().__init__()
        self.arms = nn.ModuleList(Predict(width, rank, kind) for _ in ROUTES)

    def forward(self, route, x, source):
        return self.arms[ROUTES.index(route)](x, source)


def recover(x, y, target):
    delta = target.detach().float() - x.detach().float()
    return (y.float() - target.detach().float()).square().sum() / delta.square().sum().clamp_min(
        1e-8
    )


def visit(cell, hidden, state, valid, scan, route, bank, *, measure=False, reference_state=None):
    """Ignore a missing visit's memory. Its loss branch owns an independent cache."""
    if route not in ROUTES or route[0] * 4 != cell.layer_idx or cell.schedule != (0, 1, 2):
        raise ValueError("Cannot skip this visit")
    if reference_state is not None and reference_state is state:
        raise ValueError("Reference must not write the student cache")
    initial = hidden
    loss = None
    for d in cell.schedule:
        if d:
            hidden = torch.lerp(hidden, initial, cell.input_mix[d - 1].to(hidden.dtype).tanh())
        if d == route[1]:
            x = hidden
            hidden = x if bank is None else bank(route, x, initial)
            if measure:
                with torch.no_grad():
                    target = cell._iterate(x.detach(), d, reference_state, valid, scan)
                loss = recover(x, hidden, target)
        else:
            hidden = cell._iterate(hidden, d, state, valid, scan)
    return hidden, loss


def fit_routes(train_features, train_cost, dev_features, *, neighbors=5):
    """Fix the global best route and train-only kNN estimate before seeing dev outcomes."""
    if (
        train_features.ndim != 2
        or dev_features.ndim != 2
        or train_features.shape[1] != dev_features.shape[1]
        or train_cost.shape != (train_features.shape[0], len(ROUTES))
        or not 0 < neighbors <= train_features.shape[0]
        or not torch.isfinite(train_cost).all()
    ):
        raise ValueError("Bad routing data")
    n = F.normalize
    distance = n(dev_features.float(), dim=-1) @ n(train_features.float(), dim=-1).T
    ids = distance.topk(neighbors, dim=1).indices
    risk = train_cost[ids].mean(1)
    return {
        "fixed": [int(train_cost.mean(0).argmin())] * len(dev_features),
        "knn": risk.argmin(1).tolist(),
    }
