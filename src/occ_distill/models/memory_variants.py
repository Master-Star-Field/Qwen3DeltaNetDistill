"""One selected pair per later visit. No token loop and no future-state seeding.

The first visit owns the shared history. A later query replays that history
with the first visit's chunk-entry state. Refine adds causal, position-local
delta writes that pass from visit two to visit three, not to earlier tokens.
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

MODES = ("transport", "private", "refine")


def section(x, index, n=1):
    return x[:, :, n * index : n * (index + 1)].contiguous()


def splice(x, index, replacement, n=1):
    return torch.cat(
        (x[:, :, : n * index], replacement, x[:, :, n * (index + 1) :]), dim=2
    ).contiguous()


def without(x, index, n=1):
    return splice(x, index, x[:, :, :0], n)


def insert(x, index, replacement, n=1):
    return torch.cat((x[:, :, : n * index], replacement, x[:, :, n * index :]), dim=2).contiguous()


def delta(q, k, v, g, beta, initial):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return chunk_gated_delta_rule(
        q=q.contiguous(),
        k=k.contiguous(),
        v=v.contiguous(),
        g=g.contiguous(),
        beta=beta.contiguous(),
        initial_state=initial,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )


def corrected(query, base, writes):
    """Apply temporary outer products, using the same query scale as the FLA scan."""
    unit = F.normalize(query.float(), dim=-1, eps=1e-6)
    result = base.float()
    for key, error in writes:
        coefficient = (unit * key).sum(-1, keepdim=True) * (query.size(-1) ** -0.5)
        result = result + coefficient * error
    return result.to(base.dtype)


class Reader(nn.Module):
    def __init__(self, mode, width=128, rank=32):
        super().__init__()
        if mode not in MODES or not 1 <= rank < width:
            raise ValueError("Invalid memory architecture")
        self.mode = mode
        self.p = nn.Parameter(torch.eye(width))
        self.q = nn.Parameter(torch.eye(width))
        self.scale = nn.Parameter(torch.full((2, width), 0.01))
        if mode == "private":
            self.encode = nn.Parameter(nn.init.orthogonal_(torch.empty(width, rank)))
            self.decode = nn.Parameter(self.encode.detach().T.contiguous().clone())
        if mode == "refine":
            self.write_key = nn.Parameter(torch.eye(width))
            self.write_value = nn.Parameter(torch.eye(width))
            self.rate = nn.Parameter(torch.full((2,), -1.0))

    def forward(self, inputs, history, writes, states, idx, op=delta):
        q, k, v, g, beta = inputs
        key, value, decay, strength, entry = history
        aligned = q @ self.p
        base, _ = op(aligned, key, value, decay, strength, entry)
        if self.mode == "refine":
            axis = k @ self.write_key
            prev, _ = op(axis, key, value, decay, strength, entry)
            approx = corrected(axis, prev, writes).float() * (q.size(-1) ** 0.5)
            residual = (v @ self.write_value).float() - approx
            residual = residual * (beta.float() * self.rate.sigmoid()).unsqueeze(-1)
            writes.append((F.normalize(axis.float(), dim=-1, eps=1e-6), residual))
            base = corrected(aligned, base, writes)
        result = base @ self.q
        if self.mode == "private":
            # U_t in R^(128 x 32), V^T in R^(32 x 128).
            slot = ("low_rank", idx)
            low, states[slot] = op(q, k, v @ self.encode, g, beta, states.get(slot))
            result = result + low @ self.decode
        return result


class Bank(nn.Module):
    def __init__(self, mode, targets, width=128, rank=32):
        super().__init__()
        if len(targets) != 2 or any(type(i) is not int or i not in range(16) for i in targets):
            raise ValueError("Invalid paired-head selection")
        self.mode = mode
        self.targets = targets
        self.readers = nn.ModuleList(Reader(mode, width, rank) for _ in targets)
        if mode == "refine":
            self.first_key = nn.Parameter(torch.eye(width))
            self.first_value = nn.Parameter(torch.eye(width))

    def apply_heads(self, depth, idx, inputs, states, memory, op=delta):
        q, k, v, g, beta = inputs
        if q.shape[2] * 2 != v.shape[2]:
            raise ValueError("Expected grouped value heads")
        origin = self.targets[0]
        if depth == 0:
            initial = states.get(idx)
            if self.mode == "refine":
                k = splice(k, origin, section(k, origin) @ self.first_key)
                v = splice(v, origin, section(v, origin, 2) @ self.first_value, 2)
            result, states[idx] = op(q, k, v, g, beta, initial)
            entry = (
                None if initial is None else initial[:, 2 * origin : 2 * origin + 2].contiguous()
            )
            memory["history"] = (
                section(k, origin),
                section(v, origin, 2),
                section(g, origin, 2),
                section(beta, origin, 2),
                entry,
            )
            memory["writes"] = []
            return result
        j = self.targets[depth - 1]
        rest = tuple(without(x, j, n) for x, n in zip(inputs, (1, 1, 2, 2, 2), strict=True))
        native, states[idx] = op(*rest, states.get(idx))
        chosen = tuple(section(x, j, n) for x, n in zip(inputs, (1, 1, 2, 2, 2), strict=True))
        branch = self.readers[depth - 1](
            chosen, memory["history"], memory["writes"], states, idx, op
        )
        return insert(native, j, branch, 2)


def scan(depth, bank, memory, view, x, cache, attention_mask):
    if cache is None:
        raise ValueError("Expected an episode cache")
    if attention_mask is not None:
        x = x * attention_mask.unsqueeze(-1).to(x.dtype)
    b, t, _ = x.shape
    idx = view.layer_idx
    raw = view.in_proj_qkv(x).transpose(1, 2)
    tail = view.conv_kernel_size - 1
    old = cache.conv.get(idx)
    if old is None:
        old = raw.new_zeros(b, view.conv_dim, tail)
    joined = torch.cat((old, raw), dim=-1)
    cache.conv[idx] = joined[:, :, -tail:].detach()
    mixed = F.silu(F.conv1d(joined, view.conv1d.weight, groups=view.conv_dim)).transpose(1, 2)
    q, k, v = mixed.split((view.key_dim, view.key_dim, view.value_dim), dim=-1)
    q = q.reshape(b, t, view.num_k_heads, view.head_k_dim).contiguous()
    k = k.reshape_as(q).contiguous()
    v = v.reshape(b, t, view.num_v_heads, view.head_v_dim).contiguous()
    beta = view.in_proj_b(x).sigmoid()
    g = -view.A_log.float().exp() * F.softplus(view.in_proj_a(x).float() + view.dt_bias.float())
    raw = bank.apply_heads(depth, idx, (q, k, v, g, beta), cache.recurrent, memory)
    z = view.in_proj_z(x).reshape(-1, view.head_v_dim)
    y = view.norm(raw.reshape(-1, view.head_v_dim), z).reshape(
        b, t, view.num_v_heads, view.head_v_dim
    )
    if depth:
        j = bank.targets[depth - 1]
        s = bank.readers[depth - 1].scale.tanh().to(y.dtype)
        y = splice(y, j, section(y, j, 2) * s, 2)
    return view.out_proj(y.flatten(2))


class SharedGroup(nn.Module):
    def __init__(self, cell, bank):
        super().__init__()
        self.cell = cell
        self.bank = bank

    def forward(self, hidden, position_embeddings=None, attention_mask=None, cache=None):
        x0 = hidden
        memory = {}
        for d in range(3):
            if d:
                hidden = torch.lerp(hidden, x0, self.cell.input_mix[d - 1].to(hidden.dtype).tanh())
            hidden = self.cell._iterate(
                hidden, d, cache, attention_mask, partial(scan, d, self.bank, memory)
            )
        return hidden
