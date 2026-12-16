"""Experimental four-bit lookup tables for two corrections to a BF16 loop base.

Only the per-visit linear projections are encoded. The reference decoder is
intentionally separate from the fused deployment path. It keeps exact zero
corrections, including the coordinates tied during loop initialization.
"""

from dataclasses import dataclass

import torch

GROUP = 64
LEVELS = 16
ITERATIONS = 4
SAMPLES = 4096
MODES = ("equal", "first", "matched")


def bits(x):
    if x.ndim != 1 or x.dtype != torch.bool or not x.numel() or x.numel() % 8:
        raise ValueError("A full number of selector bytes is required")
    shift = torch.arange(8, device=x.device, dtype=torch.uint8)
    return (x.reshape(-1, 8).byte() << shift).sum(1, dtype=torch.uint8)


def selectors(x):
    if x.ndim != 1 or x.dtype != torch.uint8 or not x.numel():
        raise ValueError("Expected packed binary selectors")
    shift = torch.arange(8, device=x.device, dtype=torch.uint8)
    return ((x[:, None] >> shift) & 1).flatten().bool()


def nibbles(x):
    if x.ndim != 2 or x.shape[1] != GROUP or not len(x) or x.dtype != torch.uint8 or x.max() > 15:
        raise ValueError("Expected groups of four-bit codes")
    return x[:, ::2] | (x[:, 1::2] << 4)


@dataclass(frozen=True)
class VisitTable:
    codes: torch.Tensor
    step: torch.Tensor
    index: torch.Tensor
    centers: torch.Tensor

    def bytes(self):
        return sum(
            t.numel() * t.element_size() for t in (self.codes, self.step, self.index, self.centers)
        )

    def restore(self, core):
        g = core.numel() // GROUP
        if (
            core.ndim != 2
            or core.dtype != torch.bfloat16
            or not g
            or core.size(1) % GROUP
            or g % 8
            or self.codes.shape != (g, GROUP // 2)
            or self.codes.dtype != torch.uint8
            or self.step.shape != (g,)
            or self.step.dtype != core.dtype
            or self.index.shape != (g // 8,)
            or self.centers.shape != (2, LEVELS)
            or self.centers.dtype != core.dtype
            or any(
                t.device != core.device for t in (self.codes, self.step, self.index, self.centers)
            )
            or not torch.isfinite(self.centers).all()
            or not torch.isfinite(self.step).all()
            or (self.step < 0).any()
            or not (self.centers == 0).any(dim=1).all()
            or (self.centers[:, 1:] < self.centers[:, :-1]).any()
        ):
            raise ValueError("Invalid grouped visit table")
        choice = selectors(self.index)
        codes = torch.stack((self.codes & 15, self.codes >> 4), dim=2).reshape(g, GROUP)
        approx = self.centers.flatten()[(codes + choice.byte()[:, None] * LEVELS).long()].float()
        return (
            (core.float().reshape(g, GROUP) + approx * self.step.float()[:, None])
            .reshape_as(core)
            .bfloat16()
        )


def _nearest(x, table):
    middle = (table[1:] + table[:-1]) * 0.5
    return torch.bucketize(x.contiguous(), middle)


def _cost(x, table, importance):
    index = _nearest(x, table)
    diff = x - table[index]
    return index, (diff.square() * importance).sum(1)


def _sample(count):
    if count <= SAMPLES:
        return torch.arange(count)
    # Jitter inside disjoint intervals so the fixed stride cannot alias columns.
    jitter = torch.rand(SAMPLES, generator=torch.Generator().manual_seed(70), dtype=torch.float64)
    return ((torch.arange(SAMPLES) + jitter) * (count / SAMPLES)).long()


def learn(diff, weights):
    """Fit two codebooks on deterministic groups using float64 CPU reductions."""
    if (
        diff.ndim != 2
        or diff.shape[-1] != GROUP
        or not len(diff)
        or weights.shape != diff.shape
        or diff.device != weights.device
        or not torch.isfinite(diff).all()
        or not torch.isfinite(weights).all()
        or (weights <= 0).any()
    ):
        raise ValueError("A positive channel importance per coefficient is required")
    ids = _sample(len(diff)).to(diff.device)
    raw = diff.index_select(0, ids).cpu().double()
    scales = raw.abs().amax(1, keepdim=True)
    x = raw / scales.clamp_min(1e-30)
    imp = weights.index_select(0, ids).cpu().double() * scales.square()
    grid = torch.linspace(0, 1, LEVELS, dtype=torch.float64)
    delta = 0.5 / (LEVELS - 1)
    centroids = torch.quantile(x, torch.cat([grid, delta + (1 - delta) * grid])).view(2, LEVELS)
    zero = centroids.abs().argmin(1)
    centroids[torch.arange(2), zero] = 0
    for _ in range(ITERATIONS):
        (a, p), (b, q) = (_cost(x, c, imp) for c in centroids)
        take = q < p
        code = torch.where(take[:, None], b + LEVELS, a).flatten()
        mass = torch.bincount(code, imp.flatten(), minlength=2 * LEVELS)
        sums = torch.bincount(code, (x * imp).flatten(), minlength=2 * LEVELS)
        current = centroids.flatten()
        used = mass > 0
        current[used] = sums[used] / mass[used]
        centroids[torch.arange(2), zero] = 0
        centroids = centroids.sort(1).values
        zero = centroids.abs().argmin(1)
    return centroids.to(dtype=torch.bfloat16, device=diff.device)


def _fit_choice(core, target, imp, table):
    """Group scale search. Retain the best actual BF16 result per group."""
    d = target - core
    s = d.abs().amax(1, keepdim=True).bfloat16().float()
    best = None
    for i in range(3):
        codes = _nearest(d / s.clamp_min(1e-30), table)
        values = table[codes]
        approx = (core + values * s).bfloat16().float()
        error = ((approx - target).square() * imp).sum(1)
        if best is None:
            best = error, codes.byte(), s[:, 0]
        else:
            better = error < best[0]
            best = (
                torch.where(better, error, best[0]),
                torch.where(better[:, None], codes.byte(), best[1]),
                torch.where(better, s[:, 0], best[2]),
            )
        if i < 2:
            mass = (imp * values.square()).sum(1, keepdim=True)
            estimate = (d * values * imp).sum(1, keepdim=True) / mass.clamp_min(1e-30)
            s = torch.where(mass > 0, estimate.clamp_min(0), s).bfloat16().float()
    return best


def _prepare(core, target, energy):
    if (
        core.ndim != 2
        or core.dtype != torch.bfloat16
        or core.shape != target.shape
        or target.dtype != core.dtype
        or core.numel() % (8 * GROUP)
        or not core.numel()
        or core.size(1) % GROUP
        or energy.shape != (core.size(1),)
        or energy.device != core.device
        or target.device != core.device
        or not energy.is_floating_point()
        or not torch.isfinite(energy).all()
        or (energy < 0).any()
        or not torch.isfinite(core).all()
        or not torch.isfinite(target).all()
    ):
        raise ValueError("Expected finite aligned BF16 weights and per-channel input energy")
    h = energy.float()
    h = (h / h.mean().clamp_min(1e-30)).clamp_min(1e-6)
    return (
        core.float().reshape(-1, GROUP),
        target.float().reshape(-1, GROUP),
        h.expand(core.shape).reshape(-1, GROUP),
    )


@torch.no_grad()
def encode(core, target, energy):
    x, y, w = _prepare(core, target, energy)
    tables = learn(y - x, w)
    a, b = (_fit_choice(x, y, w, c.float()) for c in tables)
    mask = b[0] < a[0]
    packed = VisitTable(
        nibbles(torch.where(mask[:, None], b[1], a[1])),
        torch.where(mask, b[2], a[2]).bfloat16(),
        bits(mask),
        tables,
    )
    restored = packed.restore(core)
    if not torch.isfinite(restored).all() or ((core == target) & (restored != core)).any():
        raise ValueError("Changed an exact shared coordinate")
    # Verify both the actual nibble order and the packed selector.
    loss = ((restored.float().reshape_as(x) - y).square() * w).sum(1)
    if not torch.equal(loss, torch.minimum(a[0], b[0])):
        raise ValueError("Decoded values disagree with the encoder")
    return packed


@torch.no_grad()
def uniform(core, target, energy):
    """Symmetric INT4 control with the same two group scale refinements."""
    x, y, w = _prepare(core, target, energy)
    table = torch.arange(-7, 8, device=core.device, dtype=torch.float32) / 7
    _, codes, scale = _fit_choice(x, y, w, table)
    return (x + table[codes.long()] * scale[:, None]).view_as(core).bfloat16()
