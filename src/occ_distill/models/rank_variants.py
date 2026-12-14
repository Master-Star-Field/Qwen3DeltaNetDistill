"""Changes to #86. Keep its shared matrices, calibrated factors and three visits."""

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models import rank_loop as rank


class ResidualMap(nn.Module):
    """Start at the exact linear map. Modulate only the two factorized visits."""

    def __init__(self, base, mode):
        super().__init__()
        if mode not in ("B", "C") or base.start != 1:
            raise ValueError("Expected the two-offset RMS architecture")
        self.base = base
        self.mode = mode
        width = base.right[0].shape[0] if mode == "B" else base.weight.shape[0]
        self.gain = nn.Parameter(base.weight.new_zeros(2, width))

    def forward(self, x, *, depth):
        if depth not in (0, 1, 2):
            raise ValueError("Unexpected visit")
        u = F.linear(x, self.base.weight)
        if not depth:
            return u
        i = depth - 1
        z = F.linear(x, self.base.right[i])
        gain = self.gain[i].to(z.dtype)
        if self.mode == "B":
            return u + F.linear(z + gain * F.silu(z), self.base.left[i])
        residual = F.linear(z, self.base.left[i])
        return (u + residual) + gain * u * torch.tanh(residual)


def cost(mode):
    base = rank.storage("rms", 256)
    gains = {"B": 16 * 6 * 256, "C": 16 * sum(m for m, n in rank.DIMS), "D": 0}
    base["gain_parameters"] = gains[mode]
    base["estimated_bytes"] += 2 * gains[mode]
    if base["estimated_bytes"] > rank.TARGET:
        raise ValueError("Storage limit exceeded")
    return base


class ActivationSketch:
    """Common token projections for the three visits. Only teacher training data."""

    def __init__(self, teacher, seed, width=384):
        self.teacher = teacher
        self.seed = seed
        self.width = width
        self.hooks = []
        self.rows = {}
        self.counts = {}

    @torch.no_grad()
    def observe(self, idx, module, args):
        x = args[0].detach().flatten(0, -2)
        step = self.counts.get(idx, 0)
        self.counts[idx] = step + 1
        gen = torch.Generator(device=x.device).manual_seed(self.seed + step)
        with torch.autocast(x.device.type, enabled=False):
            r = torch.randn(x.size(0), self.width, device=x.device, generator=gen)
            if idx not in self.rows:
                self.rows[idx] = r.new_zeros(x.size(1), self.width)
            self.rows[idx].addmm_(x.float().T, r)

    def __enter__(self):
        for i, block in enumerate(self.teacher.layers):
            if i % 4 != 3:
                hook = block.mlp.down_proj.register_forward_pre_hook(partial(self.observe, i))
                self.hooks.append(hook)
        return self

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()


@torch.no_grad()
def match(source, target, candidates=48, tile=512):
    """One-to-one matching by signed activation cosine, strongest edges first."""
    if source.ndim != 2 or source.shape != target.shape or not len(source):
        raise ValueError("Incompatible signatures")
    a, b = [F.normalize(v.float(), dim=1) for v in (source, target)]
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Invalid activation signature")
    n = len(a)
    k = min(candidates, n)
    scores, ids = [], []
    for chunk in a.split(tile):
        s, j = (chunk @ b.T).topk(k)
        scores.append(s)
        ids.append(j)
    ids = torch.cat(ids).flatten().cpu().tolist()
    order = torch.cat(scores).flatten().cpu().argsort(descending=True, stable=True).tolist()
    taken = [False] * n
    mapping = [-1] * n
    for pos in order:
        src, dst = pos // k, ids[pos]
        if mapping[src] == -1 and not taken[dst]:
            mapping[src] = dst
            taken[dst] = True
    spare = iter(i for i, flag in enumerate(taken) if not flag)
    perm = torch.tensor([next(spare) if i < 0 else i for i in mapping], device=a.device)
    if not torch.equal(perm.sort().values, torch.arange(n, device=a.device)):
        raise RuntimeError("Alignment is not a permutation")
    before = float((a * b).sum(1).mean())
    after = float((a * b[perm]).sum(1).mean())
    if after < before:
        return torch.arange(n, device=a.device), before, before
    return perm, before, after


def aligned(weight, energy, perm, down):
    if down:
        return weight.index_select(1, perm), energy.index_select(0, perm)
    return weight.index_select(0, perm), energy


def build(teacher, moments, mode, seed, sketch=None):
    sizes = cost(mode)
    cells = rank.build(teacher, moments, "rms", 256, 5632, seed)
    diagnostics = {}
    if mode == "D" and (
        sketch is None or len(sketch.counts) != 24 or set(sketch.counts.values()) != {32}
    ):
        raise ValueError("Missing or unequal calibration history")
    for g, group in enumerate(cells):
        cell = group[0]
        if mode != "D":
            for key, base in list(cell.projections.items()):
                cell.projections[key] = ResidualMap(base, mode)
            continue
        indices = [4 * g + d for d in range(3)]
        perms = [torch.arange(rank.FFN, device=sketch.rows[indices[0]].device)]
        for idx in indices[1:]:
            p, before, after = match(sketch.rows[indices[0]], sketch.rows[idx])
            perms.append(p)
            diagnostics[str(idx)] = dict(
                cosine_before=before,
                cosine_after=after,
                changed=int((p != perms[0]).sum()),
                permutation=p.tolist(),
            )
        for j, path in enumerate(rank.PROJECTIONS[3:], 3):
            values = [
                aligned(
                    teacher.layers[idx].get_submodule(path).weight, moments[idx, path], perm, j == 5
                )
                for idx, perm in zip(indices, perms, strict=True)
            ]
            weights, energy = zip(*values, strict=True)
            cell.projections[path.split(".")[-1]] = rank.RankMap(
                weights, energy, "rms", 256, seed + 100 * g + 3 * j
            )
    cores, sides = rank.split_parameters(cells)
    actual = sum(p.numel() for p in cores + sides)
    if actual != sizes["cores"] + sizes["sides"] + sizes["gain_parameters"] + 16:
        raise ValueError("Unexpected parameter count")
    return cells, sizes, diagnostics
