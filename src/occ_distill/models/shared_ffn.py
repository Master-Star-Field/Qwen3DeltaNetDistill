"""Learn cross-block subspaces of the lost FFN transformation, in residual coordinates.

Least squares uses only calibration fragments. The student may be evaluated with
no branch or with a rank-restricted private / cross-depth recovery branch.
"""

from functools import partial
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models.shared_basis import Factors
from occ_distill.models.shared_history import reduced_rank

# Same number of factor parameters (within 4%) for local, tied and bi-tied.
RANKS = {"private": 64, "output": 120, "input": 120, "tucker": 472, "pairs": 288}
SLOTS = tuple(i for i in range(32) if i % 4 != 3)


def size(mode, r):
    if mode == "private":
        return 2 * 2560 * r * 24
    if mode in ("input", "output"):
        return 25 * 2560 * r
    if mode in ("tucker", "pairs"):
        return (1 if mode == "tucker" else 4) * 2 * 2560 * r + 24 * r * r
    raise ValueError("Invalid decoder")


def ffn(cell, x, d):
    p = cell.projections
    return p["down_proj"](F.silu(p["gate_proj"](x, depth=d)) * p["up_proj"](x, depth=d), depth=d)


class LossStats:
    def __init__(self):
        self.xx = {}
        self.xy = {}

    def add(self, idx, x, y):
        x = x.detach().float().reshape(-1, x.shape[-1])
        y = y.detach().float().reshape(-1, y.shape[-1])
        if idx not in self.xx:
            self.xx[idx] = x.new_zeros(x.shape[-1], x.shape[-1])
            self.xy[idx] = x.new_zeros(x.shape[-1], y.shape[-1])
        self.xx[idx].addmm_(x.T, x)
        self.xy[idx].addmm_(x.T, y)


@contextmanager
def observe(parent, short, stats):
    handles = []
    seen = {}

    def before(idx, module, args, output):
        seen[idx] = output

    def after(g, module, args, kwargs, output):
        d = kwargs["depth"]
        idx = 4 * g + d
        x = seen.pop(idx)
        target = output.float() - ffn(short[g][0], x, d).float()
        stats.add(idx, x, target)

    try:
        for g, blocks in enumerate(parent):
            cell = blocks[0]
            for d, gate in enumerate(cell.gates):
                h = gate.ffn_norm.register_forward_hook(partial(before, g * 4 + d))
                handles.append(h)
            h = cell.projections["down_proj"].register_forward_hook(
                partial(after, g), with_kwargs=True
            )
            handles.append(h)
        yield
    finally:
        for h in handles:
            h.remove()


def inverse_action(xx, xy, ridge):
    a = xx.double().clone()
    a.diagonal().add_(ridge * a.diagonal().mean().clamp_min(1e-10))
    return torch.cholesky_solve(xy.double(), torch.linalg.cholesky(a)).float()


def leading(gram, r):
    return torch.linalg.eigh((gram + gram.T) * 0.5).eigenvectors[:, -r:].contiguous()


def param(w):
    return nn.Parameter(w.bfloat16().contiguous(), requires_grad=False)


@torch.no_grad()
def fit(stats, mode, r, ridge=0.1):
    if mode not in RANKS or sorted(stats.xx) != sorted(stats.xy) or not stats.xx:
        raise ValueError("Missing or incompatible stats")
    slots = sorted(stats.xx)
    values = nn.ModuleDict()
    if mode == "private":
        for j in slots:
            a, b = reduced_rank(stats.xx[j], stats.xy[j], r, ridge)
            values[str(j)] = Factors(param(b.T), param(a))
        return values
    group = 6 if mode == "pairs" else len(slots)
    for start in range(0, len(slots), group):
        indices = slots[start : start + group]
        sample = stats.xx[indices[0]]
        u0 = torch.zeros_like(sample)
        v0 = torch.zeros_like(sample)
        full = {}
        for j in indices:
            x, y = stats.xx[j], stats.xy[j]
            w = inverse_action(x, y, ridge)
            full[j] = w
            u0.addmm_(y.T, w)
            v0.addmm_(w, w.T)
        u = leading(u0, r)
        v = leading(v0, r)
        out = param(u)
        inp = param(v)
        for j in indices:
            if mode == "output":
                item = Factors(out, param(full[j] @ u))
            else:
                x, y = stats.xx[j], stats.xy[j]
                coef = inverse_action(v.T @ x @ v, v.T @ y, ridge)
                if mode == "input":
                    item = Factors(param(coef.T), inp)
                else:
                    item = Factors(out, inp, param(u.T @ coef.T))
            values[str(j)] = item
    return values


@contextmanager
def apply(groups, arms):
    inputs = {}
    handles = []

    def record(idx, mod, args, result):
        inputs[idx] = result

    def correct(g, mod, args, kwargs, result):
        idx = 4 * g + kwargs["depth"]
        return result + arms[str(idx)](inputs.pop(idx)).to(result.dtype)

    try:
        for g, blocks in enumerate(groups):
            c = blocks[0]
            for d, gate in enumerate(c.gates):
                handles.append(gate.ffn_norm.register_forward_hook(partial(record, 4 * g + d)))
            handles.append(
                c.projections["down_proj"].register_forward_hook(
                    partial(correct, g), with_kwargs=True
                )
            )
        yield
    finally:
        for h in handles:
            h.remove()
