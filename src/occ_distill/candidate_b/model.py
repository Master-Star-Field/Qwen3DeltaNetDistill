"""Wide step-specific low-rank corrections for all eight OCC groups."""

import copy
from types import SimpleNamespace
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models.rank_loop import DIMS
from occ_distill.models.skip_rank import Predict
from occ_distill.models.loop_delta import PROJECTIONS, DepthGates

RANKS = (128, 64, 256, 128, 256, 256)
ELIGIBLE = (2, 3, 4, 5, 6)
WIDTH = 32


def check_grid(ranks):
    """A transfer must preserve both factor shapes in aggregate and gate costs."""
    if ranks is None:
        return (RANKS,) * 8
    grid = tuple(tuple(row) for row in ranks)
    if len(grid) != 8 or any(
        len(row) != len(RANKS) or any(type(r) is not int or r <= 0 for r in row) for row in grid
    ):
        raise ValueError("expected eight by six projection ranks")
    for j, initial in enumerate(RANKS):
        for eligible in (False, True):
            delta = [row[j] - initial for g, row in enumerate(grid) if (g in ELIGIBLE) == eligible]
            if (
                any(x not in (-WIDTH, 0, WIDTH) for x in delta)
                or sum(delta)
                or delta.count(WIDTH) > 1
            ):
                raise ValueError("unbalanced or excessive transfer within a projection family")
    return grid


def route_tuple(route):
    route = tuple(route)
    if len(route) > 3 or tuple(sorted(set(route))) != route or not set(route).issubset(ELIGIBLE):
        raise ValueError(f"unsupported skip mask {route}")
    return route


def budget():
    sides = 16 * sum(r * (m + n) for (m, n), r in zip(DIMS, RANKS, strict=True))
    gates = 16 * sum((r // WIDTH) * (n + 1) for (_, n), r in zip(DIMS, RANKS, strict=True))
    gain = 16 * sum(m for m, _ in DIMS)
    skip = len(ELIGIBLE) * sum(RANKS) // WIDTH
    bridges = len(ELIGIBLE) * (2560 * 3 + 2560 * 64 * 2)
    router = (5121 + 1) * 128 + (128 + 1) * 64
    special = (sides + gates + gain + skip + bridges + router) * 2
    return dict(
        factors=2 * sides,
        gates=2 * gates,
        gains=2 * gain,
        skip_bias=2 * skip,
        bridges=2 * bridges,
        router=2 * router,
        bf16=4_804_401_184 + special,
        packed=2_267_052_064 + special,
    )


@torch.no_grad()
def weighted_factors(delta, power, rank, seed):
    """Randomized activation-RMS weighted SVD. Never rescale an already fitted delta."""
    m, n = delta.shape
    if power.shape != (n,) or rank > min(n, m) or rank < 1 or not bool(torch.isfinite(power).all()):
        raise ValueError("inconsistent initial moments or rank")
    with torch.autocast(delta.device.type, enabled=False):
        rms = power.float().sqrt()
        if not bool(rms.mean() > 0):
            raise ValueError("empty activation statistics")
        rms = (rms / rms.mean()).clamp_min(0.02)
        d = delta.float() * rms
        gen = torch.Generator(device=d.device).manual_seed(seed)
        omega = torch.randn(n, min(rank + 24, m, n), device=d.device, generator=gen)
        q = torch.linalg.qr(d @ omega, mode="reduced").Q
        for _ in range(2):
            z = torch.linalg.qr(d.T @ q, mode="reduced").Q
            q = torch.linalg.qr(d @ z, mode="reduced").Q
        u, s, vh = torch.linalg.svd(q.T @ d, full_matrices=False)
        scale = s[:rank].sqrt()
        return ((q @ u[:, :rank]) * scale).contiguous(), (
            (scale[:, None] * vh[:rank]) / rms
        ).contiguous()


class StepProjection(nn.Module):
    def __init__(self, weights, moments, rank, seed, *, allow_skip=False):
        super().__init__()
        if len(weights) != 3 or rank % WIDTH or rank <= 0:
            raise ValueError("three visits and whole modulation groups required")
        self.weight = nn.Parameter(weights[0].detach().float().clone())
        m, n = self.weight.shape
        if any(w.shape != (m, n) for w in weights) or rank > min(m, n):
            raise ValueError("incompatible projection geometry")
        self.left = nn.ParameterList()
        self.right = nn.ParameterList()
        for depth in (1, 2):
            if moments is None:
                b, a = self.weight.new_empty(m, rank), self.weight.new_empty(rank, n)
            else:
                delta = weights[depth].detach().float() - self.weight.detach()
                b, a = weighted_factors(delta, moments[depth], rank, seed + depth)
                del delta
            self.left.append(nn.Parameter(b))
            self.right.append(nn.Parameter(a))
        self.gate = nn.Parameter(self.weight.new_zeros(2, rank // WIDTH, n))
        self.bias = nn.Parameter(self.weight.new_zeros(2, rank // WIDTH))
        self.gain = nn.Parameter(self.weight.new_zeros(2, m))
        self.skip_bias = nn.Parameter(self.weight.new_zeros(rank // WIDTH)) if allow_skip else None

    def forward(self, x, *, depth, skipped=False, mute_last=False):
        if mute_last and (self.training or torch.is_grad_enabled() or skipped or depth == 0):
            raise ValueError("rank probe requires a frozen full trajectory")
        if depth not in (0, 1, 2) or skipped and (depth != 2 or self.skip_bias is None):
            raise ValueError("invalid visit or skip conditioning")
        u = F.linear(x, self.weight)
        if depth == 0:
            return u
        i = depth - 1
        z = F.linear(x, self.right[i])
        bias = self.bias[i] + self.skip_bias if skipped else self.bias[i]
        g = 2 * F.linear(x, self.gate[i], bias).sigmoid()
        z = (z.unflatten(-1, (-1, WIDTH)) * g.unsqueeze(-1)).flatten(-2)
        if mute_last:
            # Only the ephemeral activation changes. Keep the weight and GEMM shapes fixed.
            z[..., -WIDTH:] = 0
        residual = F.linear(z, self.left[i])
        return (u + residual) + self.gain[i].to(u.dtype) * u * residual.tanh()


class LoopCell(nn.Module):
    def __init__(self, layers, group, moments, seed, ranks=None):
        super().__init__()
        if ranks is None:
            ranks = RANKS
        self.first = 4 * group
        if len(layers) != 3 or any(
            t.linear_attn.layer_idx != self.first + i for i, t in enumerate(layers)
        ):
            raise ValueError("wrong GDN layer order")
        attrs = (
            "conv_dim",
            "conv_kernel_size",
            "key_dim",
            "value_dim",
            "num_k_heads",
            "head_k_dim",
            "num_v_heads",
            "head_v_dim",
        )
        self.geometry = {k: getattr(layers[0].linear_attn, k) for k in attrs}
        self.gates = nn.ModuleList(DepthGates(layer) for layer in layers)
        for gate in self.gates:
            for name in ("A_log", "dt_bias"):
                value = getattr(gate, name)
                delattr(gate, name)
                gate.register_parameter(name, nn.Parameter(value.detach().clone()))
        self.projections = nn.ModuleDict()
        for j, path in enumerate(PROJECTIONS):
            ws = [layer.get_submodule(path).weight for layer in layers]
            if tuple(ws[0].shape) != DIMS[j]:
                raise ValueError(f"unexpected matrix {path}")
            stats = None if moments is None else [moments[self.first + i, path] for i in range(3)]
            self.projections[path.split(".")[-1]] = StepProjection(
                ws, stats, ranks[j], seed + 100 * group + 3 * j, allow_skip=group in ELIGIBLE
            )
        self.mix = nn.Parameter(
            torch.zeros(2, device=layers[0].linear_attn.in_proj_a.weight.device)
        )

    def visit(self, h, d, state, valid, skipped, scan):
        controls = self.gates[d]
        project = partial(self.project, d=d, skipped=skipped)
        view = SimpleNamespace(
            **self.geometry,
            layer_idx=self.first + d,
            in_proj_a=controls.in_proj_a,
            in_proj_b=controls.in_proj_b,
            conv1d=controls.conv1d,
            norm=controls.norm,
            A_log=controls.A_log,
            dt_bias=controls.dt_bias,
            in_proj_qkv=partial(project, "in_proj_qkv"),
            in_proj_z=partial(project, "in_proj_z"),
            out_proj=partial(project, "out_proj"),
        )
        h = h + scan(view, controls.input_norm(h), cache=state, attention_mask=valid)
        x = controls.ffn_norm(h)
        y = project("down_proj", F.silu(project("gate_proj", x)) * project("up_proj", x))
        return h + y, y

    def project(self, key, x, *, d, skipped):
        return self.projections[key](x, depth=d, skipped=skipped)


class Student(nn.Module):
    def __init__(self, teacher, moments, seed=8123, *, ranks=None):
        super().__init__()
        self.rank_grid = check_grid(ranks)
        self.embedding = copy.deepcopy(teacher.embed_tokens)
        self.norm = copy.deepcopy(teacher.norm)
        self.attention = nn.ModuleList(copy.deepcopy(teacher.layers[4 * g + 3]) for g in range(8))
        self.cells = nn.ModuleList(
            LoopCell(teacher.layers[4 * g : 4 * g + 3], g, moments, seed, self.rank_grid[g])
            for g in range(8)
        )
        # Only the five bridges that can actually run are allocated.
        dev = self.embedding.weight.device
        self.bridge = nn.ModuleDict({str(g): Predict(2560, 64, "state").to(dev) for g in ELIGIBLE})
        self.float().requires_grad_(True)
        if 2 * sum(p.numel() for p in self.parameters()) != budget()["bf16"] - budget()["router"]:
            raise ValueError("text parameter accounting mismatch")

    def parts(self):
        parts = {
            k: [] for k in ("loop", "attention", "tied", "adapter_factors", "gates_gain", "bridge")
        }
        for name, p in self.named_parameters():
            if name.startswith(("embedding.", "norm.")):
                part = "tied"
            elif name.startswith(("attention.", "bridge.")):
                part = name.partition(".")[0]
            elif ".left." in name or ".right." in name:
                part = "adapter_factors"
            elif ".projections." in name and not name.endswith(".weight"):
                part = "gates_gain"
            else:
                part = "loop"
            parts[part].append(p)
        return parts

    def forward(
        self,
        ids,
        valid,
        mask,
        rope,
        state,
        route,
        *,
        features=False,
        stem_only=False,
        stem=None,
        observations=False,
        trace_updates=(),
        bypass_bridge=False,
    ):
        from occ_distill.models.blocks import gdn_forward, block_forward

        route = route_tuple(route)
        trace_updates = route_tuple(trace_updates)
        if trace_updates and (not observations or (route and trace_updates != route)):
            raise ValueError("only observe matched full and short visits")
        if bypass_bridge and (self.training or not route or trace_updates):
            raise ValueError("bridge ablation is evaluation only")
        if stem is not None and stem_only:
            raise ValueError("cannot supply and request a stem")
        h = self.embedding(ids).to(torch.bfloat16) if stem is None else stem
        hidden, ffn, updates = {}, {}, {}
        early = None
        for g in range(0 if stem is None else 2, 8):
            cell = self.cells[g]
            entry = h
            for d in (0, 1, 2):
                if d:
                    h = torch.lerp(h, entry, cell.mix[d - 1].to(h.dtype).tanh())
                observe = d == 1 and g in trace_updates
                if observe:
                    before = h
                if d == 1 and g in route:
                    if not bypass_bridge:
                        h = self.bridge[str(g)](h, entry)
                else:
                    h, y = cell.visit(h, d, state, valid, g in route and d == 2, gdn_forward)
                    if observations:
                        ffn[g, d] = y
                if observe:
                    # The identity path can hide a poor approximation of a small update.
                    # Keep a target only for visits the second branch will actually skip.
                    if route:
                        updates[g] = h.float() - before.float()
                    else:
                        src = before.detach().float()
                        updates[g] = (h.detach().float() - src, src.square().mean(-1))
            if observations:
                hidden[g] = h
            h = block_forward(self.attention[g], h, state, valid, mask, rope)
            if g == 1:
                if stem_only:
                    return h
                if features:
                    early = h.detach()
        visits = {4 * g + d for g in range(8) for d in range(3) if d != 1 or g not in route}
        if set(state.recurrent) != visits:
            raise RuntimeError("cache contains a skipped or missing visit")
        return SimpleNamespace(
            last=self.norm(h), early=early, hidden=hidden, ffn=ffn, updates=updates
        )
