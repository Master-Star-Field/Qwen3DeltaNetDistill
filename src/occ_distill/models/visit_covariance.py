"""Improve fixed visit packets by using input correlations at calibration time only.

The decoder, bit allocation, scales, codebook and selector are kept unchanged.
For each proposed change d in a tile, its exact change to the row objective
e H e' is 2 d (e H)' + d H d'. Targets are the original BF16 visit weights.
"""

import torch

from occ_distill.models import visit_tables as tables

WIDTH = tables.GROUP
DAMP = 0.05
MODES = ("diagonal", "block", "full")


@torch.no_grad()
def regularize(raw):
    """Normalize once for numerical stability. The minimizer is scale invariant."""
    if (
        raw.ndim != 2
        or raw.shape[0] != raw.shape[1]
        or not raw.numel()
        or raw.size(1) % WIDTH
        or raw.dtype != torch.float32
    ):
        raise ValueError("Invalid input Gram geometry")
    d = raw.diagonal()
    if not torch.isfinite(raw).all() or (d < 0).any() or d.max() <= 0:
        raise ValueError("Invalid input Gram values")
    h = raw / d.mean()
    # X'X is symmetric. Allow accumulation roundoff, reject a different matrix.
    for j in range(0, len(h), 1024):
        if not torch.allclose(h[j : j + 1024], h.T[j : j + 1024], rtol=2e-5, atol=2e-6):
            raise ValueError("Asymmetric Gram")
    h = (h + h.T) * 0.5
    h.diagonal().add_(h.diagonal().clamp_min(1.0e-6), alpha=DAMP)
    if not torch.isfinite(h).all() or (h.diagonal() <= 0).any():
        raise ValueError("Degenerate input Gram")
    return h


def _tiles(h):
    return (
        h.unfold(0, WIDTH, WIDTH)
        .unfold(1, WIDTH, WIDTH)
        .diagonal(dim1=0, dim2=1)
        .movedim(2, 0)
        .contiguous()
    )


def _multiply(err, h, blocks, mode):
    if mode == "diagonal":
        return err * h.diagonal()
    if mode == "block":
        v = err.reshape(len(err), -1, WIDTH).transpose(0, 1)
        return torch.bmm(v, blocks).transpose(0, 1).reshape_as(err)
    return err @ h


def _recode(old, x, y, error, gradient, weight, centers, choice, scale):
    """Propose codes for a tile. Accept the better of a single update and the set."""
    denom = weight.diagonal()
    offset = y - x + error - gradient / denom
    probe = offset / scale.clamp_min(1.0e-30)
    indices = torch.where(
        choice, tables._nearest(probe, centers[1]), tables._nearest(probe, centers[0])
    )
    indices = torch.where(x == y, old, indices)
    values = centers.flatten()[indices + choice.long() * tables.LEVELS]
    rebuilt = (x + values * scale).bfloat16().float()
    change = rebuilt - y - error
    # Compare the decoded values, including BF16 rounding and hard ties.
    linear = 2 * change * gradient
    diag = linear + change.square() * denom
    useful = diag < 0
    change = torch.where(useful, change, 0.0)
    best, where = diag.min(-1, keepdim=True)
    mask = torch.zeros_like(useful).scatter_(1, where, True) & useful
    all_delta = (change * (2 * gradient + change @ weight)).sum(1, keepdim=True)
    take = torch.where(all_delta < best.clamp_max(0), useful, mask)
    return torch.where(take, indices, old).byte(), torch.where(take, change, 0.0)


@torch.no_grad()
def improve(core, target, packet, raw, mode):
    if mode not in MODES or target.shape != core.shape or not isinstance(packet, tables.VisitTable):
        raise ValueError("Unexpected update mode or shape")
    start = packet.restore(core)
    if (
        core.device != target.device
        or core.device != raw.device
        or raw.shape != (core.size(1),) * 2
        or not torch.isfinite(core).all()
        or not torch.isfinite(start).all()
        or target.dtype != torch.bfloat16
        or not torch.isfinite(target).all()
        or ((core == target) & (start != core)).any()
    ):
        raise ValueError("Input and packet geometry mismatch")
    h = regularize(raw)
    if mode == "diagonal":
        h = h.diagonal().diag()
    tiles = _tiles(h)
    rows, cols = core.shape
    x = core.float()
    y = target.float()
    old_error = start.float() - y
    err = old_error.clone()
    gradient = _multiply(err, h, tiles, mode)
    initial = (gradient * err).sum(1, dtype=torch.float64)
    old_codes = torch.stack((packet.codes & 15, packet.codes >> 4), dim=2).reshape(rows, cols)
    codes = old_codes.clone()
    selectors = tables.selectors(packet.index).reshape(rows, -1)
    scales = packet.step.reshape(rows, -1).float()
    centers = packet.centers.float()
    order = range(cols // WIDTH)
    for reverse in (False, True):
        if reverse:
            gradient = _multiply(err, h, tiles, mode)
        for i in reversed(order) if reverse else order:
            s = slice(i * WIDTH, (i + 1) * WIDTH)
            nxt, delta = _recode(
                codes[:, s],
                x[:, s],
                y[:, s],
                err[:, s],
                gradient[:, s],
                tiles[i],
                centers,
                selectors[:, i : i + 1],
                scales[:, i : i + 1],
            )
            codes[:, s].copy_(nxt)
            err[:, s].add_(delta)
            if mode == "full":
                # Only unseen groups need to be updated in this sweep.
                rest = slice(0, s.start) if reverse else slice(s.stop, cols)
                if rest.start != rest.stop:
                    gradient[:, rest].addmm_(delta, h[s, rest])

    # Round-trip through the packet format and guard every row individually.
    def create(z):
        return tables.VisitTable(
            tables.nibbles(z.reshape(-1, WIDTH)), packet.step, packet.index, packet.centers
        )

    def score(p):
        z = p.restore(core)
        e = z.float() - y
        return z, (_multiply(e, h, tiles, mode) * e).sum(1, dtype=torch.float64)

    solution = create(codes)
    rebuilt, objective = score(solution)
    if not torch.isfinite(objective).all() or not torch.isfinite(initial).all():
        raise ValueError("Nonfinite objective")
    bad = objective > initial
    if bad.any():
        codes[bad] = old_codes[bad]
        solution = create(codes)
        rebuilt, objective = score(solution)
    if (
        solution.bytes() != packet.bytes()
        or ((core == target) & (rebuilt != core)).any()
        or (objective > initial).any()
    ):
        raise ValueError("Reconstruction proof failed")
    return solution, dict(
        before=float(initial.sum()),
        after=float(objective.sum()),
        changed=int((codes != old_codes).sum()),
        better=int((objective < initial).sum()),
        fallback=int(bad.sum()),
        rows=rows,
    )
