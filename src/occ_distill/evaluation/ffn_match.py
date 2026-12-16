"""Signed SwiGLU symmetries for post-training, three-visit FFN controls.

The channel axis is first for all three arrays. In particular D is the
transpose of down_proj, not the physical matrix stored in the network.
No trained weights are mutated. All paths use the same held-out inputs.
"""

import math
from statistics import median

import torch
import torch.nn.functional as F

from occ_distill.evaluation.fold_bounds import recode

METHODS = ("original", "activation", "distance")
COUNTS = (1, 2, 4, 8)
TOLERANCE = 3.0e-5


def energy(x):
    return float(x.double().square().sum())


def features(x):
    if x.ndim != 2 or len(x) < 2 or not torch.isfinite(x).all():
        raise ValueError("Invalid activation sample")
    t = x.double()
    t = t - t.mean(dim=0, keepdim=True)
    return F.normalize(t, dim=0, eps=1.0e-20)


def apply_ffn(weights, x):
    g, u, d = weights
    return (F.silu(x.float() @ g.float().T) * (x.float() @ u.float().T)) @ d.float()


def apply_symmetry(weights, indices):
    """Signed one-based indices. Flipping the gate is not a symmetry of SiLU."""
    g, u, d = weights
    h = g.shape[0]
    if (
        indices.dtype != torch.long
        or indices.shape != (h,)
        or not torch.equal(
            indices.abs().sort().values, torch.arange(1, h + 1, device=indices.device)
        )
    ):
        raise ValueError("The channel map is not a bijection")
    order = indices.abs() - 1
    sign = indices.sign().to(u.dtype).view(-1, 1)
    return (g[order], u[order] * sign, d[order] * sign)


def greedy(cost):
    """Parallel row proposals and deterministic minimum-cost column conflicts."""
    if (
        cost.ndim != 2
        or len(cost) != cost.shape[1]
        or not len(cost)
        or not torch.isfinite(cost).all()
    ):
        raise ValueError("Expected finite square cost")
    rows = torch.arange(len(cost), device=cost.device)
    columns = rows.clone()
    out = torch.full_like(rows, -1)
    for _ in range(64):
        if not len(rows):
            break
        current = cost if len(rows) == len(cost) else cost[rows[:, None], columns]
        low, dest = current.min(dim=1)
        best = torch.full_like(low, torch.inf)
        best.scatter_reduce_(0, dest, low, reduce="amin", include_self=True)
        rank = torch.arange(len(rows), device=rows.device)
        winner = torch.full_like(rank, len(rows))
        winner.scatter_reduce_(
            0,
            dest,
            torch.where(low == best[dest], rank, len(rows)),
            reduce="amin",
            include_self=True,
        )
        keep = winner[dest] != rank
        out[rows[~keep]] = columns[dest[~keep]]
        rows = rows[keep]
        columns = columns[winner == len(winner)]
    # For nearly identical rows, stop launching serial tie-breaking work.
    # Return and publish the tail size so this approximation is auditable.
    if len(rows):
        out[rows] = columns
    return out, len(rows)


def match_distances(ref, other):
    """Squared distance, allowing one simultaneous sign flip of u and d."""
    if len(ref) != 3 or len(other) != 3 or any(v.shape != ref[0].shape for v in (*ref, *other)):
        raise ValueError("Need equal SwiGLU maps")
    a, b, c = (v.double() for v in ref)
    x, y, z = (v.double() for v in other)
    dot = b @ y.T
    dot.addmm_(c, z.T)
    signs = dot.lt(0)
    # Use double for the reduction, including row and column relaxations.
    cost = dot.abs_().addmm_(a, x.T).mul_(-2)
    cost.add_((a.square().sum(1) + b.square().sum(1) + c.square().sum(1))[:, None])
    cost.add_((x.square().sum(1) + y.square().sum(1) + z.square().sum(1))[None, :])
    return cost.clamp_min_(0), signs


def energy_gap(ref, other):
    return sum(energy(a.double() - b.double()) for a, b in zip(ref, other, strict=True))


def pair(ref, other, x, y, cv, cw):
    """Compute each permutation using the fitting pass only."""
    a, b = features(x), features(y)
    h = a.shape[1]
    if a.shape != b.shape or h != len(ref[0]) or cv.shape != cw.shape or cv.shape[-1] != h:
        raise ValueError("Activation dimensions changed")
    rows = torch.arange(h, device=a.device)
    p = a.T @ b
    ai, k = greedy(-p.abs())
    maps = dict(original=rows + 1, activation=(ai + 1) * torch.where(p[rows, ai] < 0, -1, 1))
    del p
    cost, negative = match_distances(ref, other)
    lower = max(float(cost.min(dim=0).values.sum()), float(cost.min(dim=1).values.sum()))
    wi, j = greedy(cost)
    maps["distance"] = (wi + 1) * torch.where(negative[rows, wi], -1, 1)
    predicted = float(cost[rows, wi].sum())
    del cost, negative
    e, f = features(cv), features(cw)
    result = {}
    for name, ids in maps.items():
        neighbors = ids.abs() - 1
        sign = ids.sign()
        fit = float(((a * b[:, neighbors]).sum(0) * sign).mean())
        held = float(((e * f[:, neighbors]).sum(0) * sign).mean())
        observed = energy_gap(ref, apply_symmetry(other, ids))
        if observed + max(1.0, observed) * 1e-8 < lower or (
            name == "distance" and not math.isclose(observed, predicted, rel_tol=1e-8, abs_tol=1e-8)
        ):
            raise ValueError("Invalid relaxed matching bound")
        result[name] = dict(
            assignment=ids.cpu().tolist(),
            train=fit,
            held=held,
            residual=observed,
            tail={"original": 0, "activation": k, "distance": j}[name],
        )
    return maps, dict(floor=lower, methods=result)


def tie_order(matrices):
    """Order whole triples by the cost of replacing them with their BF16 mean."""
    center = tuple(
        torch.stack([a.float() for a in triple]).mean(0).to(triple[0].dtype)
        for triple in zip(*matrices, strict=True)
    )
    penalty = sum(
        (a.double() - b.double()).square().sum(1)
        for weights in matrices
        for a, b in zip(weights, center, strict=True)
    )
    return center, torch.argsort(penalty, stable=True)


def quantize(weights, anchor, bits):
    # During recoding, restore the physical row order and the actual group axis.
    g, u, d = weights
    g0, u0, d0 = anchor
    return (recode(g0, g, bits), recode(u0, u, bits), recode(d0.T, d.T, bits).T)


def errors(updated, reference, inputs):
    return [energy(apply_ffn(w, x) - y) for w, x, y in zip(updated, inputs, reference, strict=True)]


def assess(matrices, inputs, reference, den):
    residuals = {}
    center, order = tie_order(matrices)
    residuals["permuted"] = errors(matrices, reference, inputs)
    if any(v > TOLERANCE**2 * d for v, d in zip(residuals["permuted"], den, strict=True)):
        raise ValueError("Reordering changed FFN output")
    for numerator in COUNTS:
        idx = order[: len(order) * numerator // 8]
        tied = []
        for weights in matrices:
            item = tuple(a.clone() for a in weights)
            for a, b in zip(item, center, strict=True):
                a[idx] = b[idx]
            tied.append(item)
        residuals[f"tie_{numerator}"] = errors(tied, reference, inputs)
        del tied
    for bits in (4, 6):
        candidate = [matrices[0], *(quantize(m, matrices[0], bits) for m in matrices[1:])]
        residuals["int" + str(bits)] = errors(candidate, reference, inputs)
        del candidate
    ratios = {k: math.sqrt(sum(v) / sum(den)) for k, v in residuals.items()}
    if not all(math.isfinite(x) for x in ratios.values()):
        raise ValueError("Nonfinite FFN error")
    return dict(order=order.cpu().tolist(), errors=residuals, relative=ratios)


@torch.inference_mode()
def analyze(matrices, calibration, held, inputs):
    if any(len(part) != 3 for part in (matrices, calibration, held, inputs)):
        raise ValueError("Expected three trajectories per group")
    h, k = matrices[0][0].shape
    if h % 64 or k % 64 or any(v.shape != (h, k) for vset in matrices for v in vset):
        raise ValueError("Expected grouped weights")
    target = [apply_ffn(w, x) for w, x in zip(matrices, inputs, strict=True)]
    den = [energy(y) for y in target]
    if any(v <= 0 or not math.isfinite(v) for v in den):
        raise ValueError("Missing or non-finite target")
    matches = {}
    pairs = []
    for j in (1, 2):
        matches[j], r = pair(
            matrices[0], matrices[j], calibration[0], calibration[j], held[0], held[j]
        )
        pairs.append(r)
    results = {}
    for method in METHODS:
        update = [matrices[0]] + [apply_symmetry(matrices[j], matches[j][method]) for j in (1, 2)]
        results[method] = assess(update, inputs, target, den)
    return dict(shape=[h, k], target=den, alignment=pairs, methods=results)


def summary(rows):
    if len(rows) != 8 or [r["layer"] for r in rows] != list(range(0, 32, 4)):
        raise ValueError("Expected all eight groups")
    out = {}
    original = sum(a["methods"]["original"]["residual"] for r in rows for a in r["alignment"])
    if original <= 0:
        raise ValueError("No baseline corrections")
    for m in METHODS:
        values = {}
        for tag in [*(f"tie_{n}" for n in COUNTS), "int4", "int6", "permuted"]:
            val = [r["methods"][m]["relative"][tag] for r in rows]
            values[tag] = dict(median=median(val), maximum=max(val))
        norm = sum(a["methods"][m]["residual"] for r in rows for a in r["alignment"])
        out[m] = dict(relative_weight_norm=math.sqrt(norm / original), values=values)
    good = []
    for m in METHODS:
        for tag in ("tie_2", "tie_4", "tie_8", "int4"):
            row = out[m]["values"][tag]
            if tag == "int4" and (
                m == "original"
                or row["median"] > 0.75 * out["original"]["values"]["int4"]["median"]
            ):
                continue
            if row["median"] <= 0.10 and row["maximum"] <= 0.25:
                good.append([m, tag])
    floor = sum(a["floor"] for r in rows for a in r["alignment"])
    return dict(methods=out, floor=math.sqrt(floor / original), eligible=good)
