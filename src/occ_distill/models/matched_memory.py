"""Select causal source heads separately on calibration data. Projected-state baseline."""

from functools import partial

import torch
from torch import nn

from occ_distill.models import memory_variants as shared


class Alignment:
    """Accumulate centered linear CKA of raw pair readouts, plus value scatter."""

    def __init__(self, targets):
        self.targets = targets
        self.stats = {}
        self.scatter = None

    @torch.no_grad()
    def observe(self, idx, x, memory):
        group, depth = divmod(idx, 4)
        batch, t, h, d = x.shape
        if batch != 1 or h % 2 or depth == 3:
            raise ValueError("Unexpected recurrent output")
        with torch.autocast(x.device.type, enabled=False):
            if not depth:
                memory["source"] = x.reshape(t, h // 2, 2 * d).transpose(0, 1).float().contiguous()
                return
            a = memory["source"]
            b = shared.section(x, self.targets[group][depth - 1], 2).reshape(t, 2 * d).float()
            values = [a.sum(1), b.sum(0), a.transpose(-2, -1) @ a, b.T @ b, a.transpose(-2, -1) @ b]
            if idx not in self.stats:
                self.stats[idx] = [0] + [torch.zeros_like(u) for u in values]
            self.stats[idx][0] += t
            for i, u in enumerate(values, 1):
                self.stats[idx][i].add_(u)
            raw = x.reshape(-1, d).float()
            if self.scatter is None:
                self.scatter = raw.new_zeros(d, d)
            self.scatter.addmm_(raw.T, raw)

    def fit(self, rank):
        if len(self.stats) != 2 * len(self.targets) or self.scatter is None:
            raise ValueError("Incomplete alignment")
        sources = []
        scores = {}
        for idx in sorted(self.stats):
            t, a, b, aa, bb, ab = self.stats[idx]
            if t < 2:
                raise ValueError("Insufficient calibration")
            aa = aa - a.unsqueeze(2) * a.unsqueeze(1) / t
            bb = bb - torch.outer(b, b) / t
            ab = ab - a.unsqueeze(2) * b / t
            den = aa.square().sum((1, 2)).sqrt() * bb.norm()
            cka = ab.square().sum((1, 2)) / den.clamp_min(1e-12)
            if not torch.isfinite(cka).all():
                raise ValueError("Nonfinite head scores")
            if idx % 4 == 1:
                sources.append([])
            sources[-1].append(int(cka.argmax()))
            scores[str(idx)] = cka.tolist()
        if not 0 < rank < self.scatter.size(0):
            raise ValueError("Invalid basis rank")
        values, vectors = torch.linalg.eigh(self.scatter.cpu().double())
        basis = vectors[:, -rank:].float().to(self.scatter.device).contiguous()
        return sources, scores, basis, float(values[-rank:].sum() / values.sum().clamp_min(1e-12))


class Observe(nn.Module):
    def __init__(self, stats):
        super().__init__()
        self.stats = stats

    def apply_heads(self, depth, idx, inputs, states, memory, op=shared.delta):
        raw, states[idx] = op(*inputs, states.get(idx))
        self.stats.observe(idx, raw, memory)
        return raw


class Matched(nn.Module):
    """One real persistent write per source. Each reader uses its own trained coordinates."""

    def __init__(self, mode, targets, sources, rank=32, width=128):
        super().__init__()
        if (
            len(targets) != 2
            or len(sources) != 2
            or any(type(i) is not int or i not in range(16) for i in (*targets, *sources))
        ):
            raise ValueError("Expected two source/target indices")
        self.targets = tuple(targets)
        self.sources = tuple(sources)
        self.readers = nn.ModuleList(shared.Reader(mode, width, rank) for _ in range(2))

    def apply_heads(self, depth, idx, inputs, states, memory, op=shared.delta):
        if idx % 4 != depth:
            raise ValueError("Layer mapping changed")
        if depth == 0:
            q, k, v, g, beta = inputs
            entry = states.get(idx)
            raw, states[idx] = op(q, k, v, g, beta, entry)
            for j in set(self.sources):
                initial = None if entry is None else entry[:, 2 * j : 2 * j + 2].contiguous()
                memory[j] = (
                    (
                        shared.section(k, j),
                        shared.section(v, j, 2),
                        shared.section(g, j, 2),
                        shared.section(beta, j, 2),
                        initial,
                    ),
                    [],
                )
            return raw
        target = self.targets[depth - 1]
        source = self.sources[depth - 1]
        history, writes = memory[source]
        widths = (1, 1, 2, 2, 2)
        others = tuple(shared.without(x, target, n) for x, n in zip(inputs, widths, strict=True))
        selected = tuple(shared.section(x, target, n) for x, n in zip(inputs, widths, strict=True))
        native, states[idx] = op(*others, states.get(idx))
        # Refine writes are token-local and can only be read in the same coordinate system.
        branch = self.readers[depth - 1](selected, history, writes, states, idx, op)
        return shared.insert(native, target, branch, 2)


class Basis(nn.Module):
    """Each later head keeps its own projected history, with a common value dictionary."""

    def __init__(self, subspace, groups=8):
        super().__init__()
        self.encode = nn.Parameter(subspace.clone())
        self.decode = nn.ParameterList(
            nn.Parameter(subspace.T.contiguous().clone()) for _ in range(2 * groups)
        )

    def apply_heads(self, depth, idx, inputs, states, memory, op=shared.delta):
        group, d = divmod(idx, 4)
        if not d:
            out, states[idx] = op(*inputs, states.get(idx))
            return out
        q, k, v, g, beta = inputs
        low, states[idx] = op(q, k, v @ self.encode, g, beta, states.get(idx))
        return low @ self.decode[2 * group + d - 1]


class Group(nn.Module):
    def __init__(self, cell, bank):
        super().__init__()
        self.cell = cell
        self.bank = bank

    def forward(self, hidden, position_embeddings=None, attention_mask=None, cache=None):
        initial = hidden
        memory = {}
        for d in range(3):
            if d:
                hidden = torch.lerp(
                    hidden, initial, self.cell.input_mix[d - 1].to(hidden.dtype).tanh()
                )
            # The original scan's post-norm scalar only applies to a single matched pair.
            # Whole-head modes identify the visit via view.layer_idx instead.
            scale_visit = d if isinstance(self.bank, Matched) else 0
            scan = partial(shared.scan, scale_visit, self.bank, memory)
            hidden = self.cell._iterate(hidden, d, cache, attention_mask, scan)
        return hidden


def wrap(parent, bank):
    return nn.ModuleList(
        nn.ModuleList([Group(block[0], bank[g] if isinstance(bank, nn.ModuleList) else bank)])
        for g, block in enumerate(parent)
    )


def savings(case, rank=32, basis_rank=64):
    if case == "basis":
        return 16 * 32 * 128 * (128 - basis_rank) * 4
    if case not in shared.MODES:
        raise ValueError("Unknown memory protocol")
    return 16 * 2 * 128 * (128 - (rank if case == "private" else 0)) * 4
