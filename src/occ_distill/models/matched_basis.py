"""Exhaustive 8-block pairing on estimated *training* correction directions."""

import random
from itertools import combinations

import torch
from torch import nn

from occ_distill.models import shared_ffn as sf


def partitions(ids):
    if not ids:
        yield ()
        return
    first, *tail = ids
    for i, second in enumerate(tail):
        for rest in partitions(tail[:i] + tail[i + 1 :]):
            yield ((first, second), *rest)


def pairings(similarity, seed):
    if similarity.shape != (8, 8) or not torch.isfinite(similarity).all():
        raise ValueError("Invalid affinity")
    matrix = similarity.detach().cpu().double().tolist()
    plans = list(partitions(list(range(8))))

    def score(pairs):
        return sum(matrix[i][j] for i, j in pairs) / 4

    if len(set(plans)) != 105:
        raise ValueError("Missing a perfect matching")
    adjacent = plans[0]
    best = max(plans, key=score)
    worst = min(plans, key=score)
    options = [p for p in plans if p not in (best, worst, adjacent)]
    return {
        k: dict(pairs=p, similarity=score(p))
        for k, p in (
            ("adjacent", adjacent),
            ("best", best),
            ("worst", worst),
            ("random", random.Random(seed).choice(options)),
        )
    }


def affinity(bases):
    if len(bases) != 8:
        raise ValueError("Expected one subspace per block")
    size = bases[0][0].shape[1]
    result = torch.eye(8, device=bases[0][0].device)
    for i, j in combinations(range(8), 2):
        result[i, j] = result[j, i] = sum(
            (x.T @ y).square().sum() for x, y in zip(bases[i], bases[j], strict=True)
        ) / (2 * size)
    return result


@torch.no_grad()
def geometry(stats, r, ridge):
    data = {}
    spaces = []
    for g in range(8):
        gram = stats.xx[4 * g]
        out = torch.zeros_like(gram)
        inp = torch.zeros_like(gram)
        for j in (4 * g, 4 * g + 1, 4 * g + 2):
            x, y = stats.xx[j], stats.xy[j]
            f = sf.inverse_action(x, y, ridge)
            out.addmm_(y.T, f)
            inp.addmm_(f, f.T)
        data[g] = (out, inp)
        spaces.append((sf.leading(out, r), sf.leading(inp, r)))
    return data, affinity(spaces)


def equations(stats, idx, v, ridge):
    x = stats.xx[idx]
    y = stats.xy[idx]
    a = v.T @ x @ v
    # Match the ridge parameter used by adjacent-pair coefficients in #87.
    return sf.inverse_action(a, v.T @ y, ridge)


@torch.no_grad()
def fit(stats, data, plan, r, ridge, *, conditioned):
    result = nn.ModuleDict()
    for a, b in plan:
        out = data[a][0] + data[b][0]
        inp = data[a][1] + data[b][1]
        v = sf.leading(inp, r)
        ids = [4 * g + d for g in (a, b) for d in range(3)]
        fitted = {j: equations(stats, j, v, ridge) for j in ids}
        if conditioned:
            out = torch.zeros_like(out)
            for j in ids:
                out.addmm_(stats.xy[j].T @ v, fitted[j])
        u = sf.leading(out, r)
        left = sf.param(u)
        right = sf.param(v)
        for j in ids:
            result[str(j)] = sf.Factors(left, right, sf.param(u.T @ fitted[j].T))
    return result
