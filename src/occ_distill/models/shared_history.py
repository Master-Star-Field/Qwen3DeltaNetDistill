"""Causal first-visit memory reuse and train-only reduced rank reconstruction.

A quality probe, not the packed decoder. The diagnostic scanner recomputes
some masked channels in order to compare matched heads and measure parity.
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

KINDS = ("random", "drop", "read", "query", "fit", "rrr")
PAIR = 256
CHANNELS = 4096


def budget(kind, count, rank):
    if kind not in KINDS or count not in (1, 4) or rank != 64:
        raise ValueError("Unexpected ablation")
    slots = 16
    packed = (
        slots
        * count
        * 2560
        * {"random": 1024, "drop": 1024, "read": 512, "query": 384, "fit": 384, "rrr": 768}[kind]
        * 21
        // 32
    )
    added = 2 * slots * {"fit": count * PAIR, "rrr": rank * (CHANNELS + count * PAIR)}.get(kind, 0)
    return dict(
        projection_saving=packed - added,
        recurrent_saving=slots * count * 2 * 128 * 128 * 4,
        extra_bytes=added,
    )


def importance(output_weight, energy, group=PAIR):
    if output_weight.ndim != 2 or energy.shape != (output_weight.shape[1],) or len(energy) % group:
        raise ValueError("Expect complete value-head groups")
    return (output_weight.float().square().sum(0) * energy).reshape(-1, group).sum(-1)


def channels(scores, count, random, seed, group=PAIR):
    if scores.ndim != 1 or not 1 <= count < len(scores) or not torch.isfinite(scores).all():
        raise ValueError("Bad head energies")
    if random:
        order = torch.randperm(len(scores), generator=torch.Generator().manual_seed(seed))
        which = order[:count].to(scores.device)
    else:
        which = scores.argsort(stable=True)[:count]
    return (
        which.sort().values[:, None] * group + torch.arange(group, device=scores.device)
    ).flatten()


@torch.no_grad()
def reduced_rank(xx, xy, rank, ridge):
    """Exact ridge RRR from normal equations, with one factor of size n_out x r."""
    if (
        xx.ndim != 2
        or xx.shape != (xy.shape[0], xy.shape[0])
        or not 1 <= rank <= min(xy.shape)
        or ridge <= 0
    ):
        raise ValueError("Bad reduced rank equations")
    a = xx.double().clone()
    a.diagonal().add_(a.diagonal().mean().clamp_min(1e-10) * ridge)
    # Whiten in the metric of the ridge-augmented design. Right singular vectors
    # are the leading eigenvectors of Y' X (X'X + lambda I)^-1 X' Y.
    b = xy.double()
    full = torch.cholesky_solve(b, torch.linalg.cholesky(a))
    vec = torch.linalg.eigh(b.T @ full).eigenvectors[:, -rank:]
    return (full @ vec).float().contiguous(), vec.T.float().contiguous()


class Calibrate:
    def __init__(self):
        self.cross = {}
        self.gxx = {}
        self.diag = {}

    def add(self, idx, source, target, query):
        x, y, q = (z.reshape(-1, z.shape[-1]).float() for z in (source, target, query))
        if idx not in self.cross:
            self.cross[idx] = x.new_zeros((x.shape[-1], y.shape[-1]))
            self.diag[idx] = x.new_zeros((3, y.shape[-1]))
        self.cross[idx].addmm_(x.T, y)
        self.diag[idx].add_(torch.stack((y.square().sum(0), q.square().sum(0), (q * y).sum(0))))
        if idx % 4 == 1:
            if idx // 4 not in self.gxx:
                self.gxx[idx // 4] = x.new_zeros((x.shape[-1], x.shape[-1]))
            self.gxx[idx // 4].addmm_(x.T, x)

    def compile(self, groups, count, rank, ridge, seed):
        plans = {}
        for idx, cross in self.cross.items():
            output = groups[idx // 4][0].projections["out_proj"].effective(idx % 4)
            energy, query, cov = self.diag[idx]
            score = importance(output, energy)
            keep = channels(score, count, False, seed + idx)
            other = channels(score, count, True, seed + idx)
            fit = (cov / query.clamp_min(1e-12)).clamp(-4, 4)
            left, right = reduced_rank(self.gxx[idx // 4], cross.index_select(1, keep), rank, ridge)
            plans[idx] = dict(
                index=keep,
                random=other,
                coef=fit.index_select(0, keep).bfloat16(),
                left=left.bfloat16(),
                right=right.bfloat16(),
                scores=score,
            )
        return plans


def combine(y, src, read, query, plan, kind):
    if kind not in KINDS:
        raise ValueError("Unknown reuse policy")
    idx = plan["random"] if kind == "random" else plan["index"]
    if kind in ("random", "drop"):
        return torch.index_fill(y, -1, idx, 0.0)
    if kind == "rrr":
        restored = (src @ plan["left"]) @ plan["right"]
    elif kind == "read":
        restored = read.index_select(-1, idx)
    else:
        restored = query.index_select(-1, idx)
        if kind == "fit":
            restored = restored * plan["coef"]
    return torch.index_copy(y, -1, idx, restored.to(y.dtype))


def recurrent_reference(q, k, v, decay, beta):
    """Small CPU oracle. All reads at t use only writes <=t."""
    if q.shape != k.shape or q.ndim != 3:
        raise ValueError("Expect time, head, channel")
    s = q.new_zeros(q.shape[1], q.shape[2], v.shape[2])
    states = []
    for i in range(len(q)):
        s = s * decay[i, :, None, None]
        error = v[i] - torch.einsum("hd,hdv->hv", k[i], s)
        s = s + beta[i, :, None, None] * k[i, :, :, None] * error[:, None, :]
        states.append(s)
    trail = torch.stack(states)
    return torch.einsum("thd,thdv->thv", q, trail), trail


def scan(visit, memory, kind, plan, calibrate, view, x, cache, attention_mask):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    if cache is None or view.layer_idx in cache.recurrent:
        raise ValueError("Diagnostic is valid for one complete causal prefix per request")
    if attention_mask is not None:
        x = x * attention_mask.unsqueeze(-1).to(x.dtype)
    b, t, _ = x.shape
    raw = view.in_proj_qkv(x).transpose(1, 2)
    joined = F.pad(raw, (view.conv_kernel_size - 1, 0))
    mixed = F.silu(F.conv1d(joined, view.conv1d.weight, groups=view.conv_dim)).transpose(1, 2)
    q, k, v = mixed.split((view.key_dim, view.key_dim, view.value_dim), dim=-1)
    q = q.reshape(b, t, view.num_k_heads, view.head_k_dim).contiguous()
    k = k.reshape_as(q).contiguous()
    v = v.reshape(b, t, view.num_v_heads, view.head_v_dim).contiguous()
    beta = view.in_proj_b(x).sigmoid().contiguous()
    g = -view.A_log.float().exp() * F.softplus(view.in_proj_a(x).float() + view.dt_bias.float())
    z = view.in_proj_z(x).reshape(-1, view.head_v_dim)

    def gated(raw_read):
        return view.norm(raw_read.reshape(-1, view.head_v_dim), z).reshape(b, t, view.value_dim)

    writes = dict(k=k, v=v, beta=beta, g=g.contiguous())
    out, state = chunk_gated_delta_rule(
        q=q, **writes, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    cache.recurrent[view.layer_idx] = state
    y = gated(out)
    if visit == 0:
        memory.update(writes=writes, raw=out, features=y)
    elif kind != "parity":
        query = None
        if kind in ("query", "fit", "calibrate"):
            # Replay the first causal writes. Only q changes. Never seed the
            # second trajectory with the last state of the complete first scan.
            second, _ = chunk_gated_delta_rule(
                q=q,
                **memory["writes"],
                initial_state=None,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            query = gated(second)
        if kind == "calibrate":
            calibrate.add(view.layer_idx, memory["features"], y, query)
        else:
            read = gated(memory["raw"]) if kind == "read" else None
            y = combine(y, memory["features"], read, query, plan[view.layer_idx], kind)
    return view.out_proj(y)


class Reuse(nn.Module):
    def __init__(self, cell, kind, plan=None, calibrate=None):
        super().__init__()
        self.cell = cell
        self.kind = kind
        self.plan = plan
        self.calibrate = calibrate
        if cell.schedule != (0, 1, 2):
            raise ValueError("Expected three visits")

    def forward(self, hidden, position_embeddings=None, attention_mask=None, cache=None):
        initial = hidden
        memory = {}
        for d in self.cell.schedule:
            if d:
                hidden = torch.lerp(
                    hidden, initial, self.cell.input_mix[d - 1].to(hidden.dtype).tanh()
                )
            apply = partial(scan, d, memory, self.kind, self.plan, self.calibrate)
            hidden = self.cell._iterate(hidden, d, cache, attention_mask, apply)
        return hidden


def alter(groups, kind, plan=None, calibrate=None):
    return [[Reuse(cell[0], kind, plan, calibrate)] for cell in groups]
