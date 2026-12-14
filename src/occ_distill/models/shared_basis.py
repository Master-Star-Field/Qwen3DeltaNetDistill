"""Share trainable directions across all or selected recurrent OCC blocks.

Only matching projections share bases. U and V are the very same Parameters
at every tied site. The forward evaluates factors directly, never full offsets.
"""

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models import rank_loop as rank
from occ_distill.models.loop_delta import (
    PROJECTIONS,
    DEFAULT_SCHEDULE,
    DepthGates,
    LoopDeltaDecoder,
)

RANKS = {"private": 256, "hidden": 336, "feature": 864, "both": 1328, "pair": 800, "phase": 1104}


def pools(mode):
    slots = [(g, d) for g in range(8) for d in (1, 2)]
    if mode == "private":
        return [[s] for s in slots]
    if mode == "pair":
        return [slots[i : i + 4] for i in range(0, 16, 4)]
    if mode == "phase":
        return [slots[0::2], slots[1::2]]
    if mode not in RANKS:
        raise ValueError("Unknown basis sharing design")
    return [slots]


def budget(mode, r):
    if mode not in RANKS or not 1 <= r <= 2560:
        raise ValueError("Invalid rank")
    sides = 0
    for blocks in pools(mode):
        for m, n in rank.DIMS:
            small, big = min(m, n), max(m, n)
            if mode == "hidden":
                sides += r * (small + len(blocks) * big)
            elif mode == "feature":
                sides += r * (big + len(blocks) * small)
            elif mode == "private":
                sides += r * (m + n)
            else:
                sides += r * (m + n) + len(blocks) * r * r
    fixed = rank.storage("raw", 256)
    total = fixed["fixed"] + fixed["cores"] * 33 // 32 + 2 * sides
    return dict(sides=sides, estimated_bytes=total, rank=r, core_count=fixed["cores"])


class Factors(nn.Module):
    def __init__(self, u, v, c=None):
        super().__init__()
        self.u, self.v, self.c = u, v, c

    def forward(self, x):
        y = F.linear(x, self.v.T)
        if self.c is not None:
            y = F.linear(y, self.c)
        return F.linear(y, self.u)

    def dense(self):
        return (self.u if self.c is None else self.u @ self.c) @ self.v.T


class Map(nn.Module):
    def __init__(self, src):
        super().__init__()
        self.weight = nn.Parameter(src.detach().float().clone())
        self.visits = nn.ModuleDict()

    def forward(self, x, *, depth):
        y = F.linear(x, self.weight)
        return y if depth == 0 else y + self.visits[str(depth)](x)


class Shell(LoopDeltaDecoder):
    def __init__(self, layers):
        nn.Module.__init__(self)
        attn = layers[0].linear_attn
        self.layer_idx = attn.layer_idx
        self.geometry = {
            key: getattr(attn, key)
            for key in (
                "conv_dim",
                "conv_kernel_size",
                "key_dim",
                "value_dim",
                "num_k_heads",
                "head_k_dim",
                "num_v_heads",
                "head_v_dim",
            )
        }
        self.schedule = DEFAULT_SCHEDULE
        self.gates = nn.ModuleList(DepthGates(block) for block in layers)
        self.input_mix = nn.Parameter(torch.zeros(2, device=attn.in_proj_a.weight.device))
        self.projections = nn.ModuleDict()


def basis(deltas, r, left, seed):
    """Two deterministic power steps on the covariance of matching matrices."""
    m, n = deltas[0].shape
    width = m if left else n
    gram = deltas[0].new_zeros(width, width, dtype=torch.float32)
    for d in deltas:
        a = d.float() if left else d.float().T
        gram.addmm_(a, a.T)
    gen = torch.Generator(device=gram.device).manual_seed(seed)
    q = torch.randn(width, r, device=gram.device, generator=gen)
    for _ in range(3):
        q = torch.linalg.qr(gram @ q, mode="reduced").Q
    return nn.Parameter(q.contiguous())


@torch.no_grad()
def factorize(deltas, mode, r, seed):
    m, n = deltas[0].shape
    if mode not in RANKS or not 1 <= r <= min(m, n) or any(t.shape != (m, n) for t in deltas):
        raise ValueError("Incompatible common subspace")
    if mode == "private":
        if len(deltas) != 1:
            raise ValueError("Private factors cannot be reused")
        b, a = rank.balanced_factors(deltas[0], deltas[0].new_ones(n), r, seed)
        return [Factors(nn.Parameter(b), nn.Parameter(a.T.contiguous()))]
    two = mode in ("pair", "phase", "both")
    use_left = (m < n) == (mode == "hidden")
    u = basis(deltas, r, True, seed) if two or use_left else None
    v = basis(deltas, r, False, seed + 7) if two or not use_left else None
    result = []
    for d in deltas:
        d = d.float()
        if two:
            f = Factors(u, v, nn.Parameter((u.T @ d @ v).contiguous()))
        elif use_left:
            f = Factors(u, nn.Parameter((d.T @ u).contiguous()))
        else:
            f = Factors(nn.Parameter((d @ v).contiguous()), v)
        result.append(f)
    return result


@torch.no_grad()
def build(teacher, mode, r, seed):
    sizes = budget(mode, r)
    if sizes["estimated_bytes"] > rank.TARGET:
        raise ValueError("Exceeded the projection budget")
    groups = nn.ModuleList(
        nn.ModuleList([Shell(teacher.layers[4 * g : 4 * g + 3])]) for g in range(8)
    )
    errors = {}
    for idx, path in enumerate(PROJECTIONS):
        key = path.split(".")[-1]
        scores = []
        for g in range(8):
            groups[g][0].projections[key] = Map(teacher.layers[4 * g].get_submodule(path).weight)
        for slots in pools(mode):
            deltas = []
            for g, d in slots:
                src = teacher.layers[4 * g + d].get_submodule(path).weight
                core = groups[g][0].projections[key].weight
                deltas.append(src.float() - core)
            factors = factorize(deltas, mode, r, seed + 100 * slots[0][0] + idx * 3 + slots[0][1])
            for (g, d), delta, f in zip(slots, deltas, factors, strict=True):
                groups[g][0].projections[key].visits[str(d)] = f
                scores.append(float((delta - f.dense()).square().sum() / delta.square().sum()))
            del deltas, factors
        errors[key] = scores
    cores, sides = rank.split_parameters(groups)
    if (
        sum(p.numel() for p in sides) - 16 != sizes["sides"]
        or sum(p.numel() for p in cores) != sizes["core_count"]
    ):
        raise ValueError("Shared parameters were counted incorrectly")
    return groups, errors
