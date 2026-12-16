"""An unfrozen student, independent full-path targets, one route per whole episode."""

import copy
import random

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models import skip_rank as skip

FIXED = ((6, 2),)
DOUBLE = ((5, 1), (6, 2))


def plan(seed, epochs=3):
    """Each cycle includes all 16 single routes, 8 pairs and 8 full episodes."""
    rng = random.Random(seed)
    out = []
    for _ in range(8 * epochs):
        singles = [(r,) for r in skip.ROUTES]
        groups = list(range(8))
        rng.shuffle(groups)
        signs = [rng.randrange(2) for _ in groups]
        pairs = [
            tuple((groups[i], 1 + (signs[i] ^ flip)) for i in (j, j + 1))
            for flip in range(2)
            for j in range(0, 8, 2)
        ]
        block = singles + pairs + [()] * 8
        rng.shuffle(block)
        if not block[0]:
            j = next(i for i, v in enumerate(block) if v)
            block[0], block[j] = block[j], block[0]
        out.extend(block)
    return out


def route_map(routes):
    targets = dict(routes)
    if len(routes) != len(targets) or any(r not in skip.ROUTES for r in routes):
        raise ValueError("Invalid route")
    return targets


def trainable(module):
    # Keep packed codes/scales immutable and all floating master parameters FP32.
    for p in module.parameters():
        p.data = p.data.float()
        p.requires_grad_(True)
    return module


class DepthStudent(nn.Module):
    def __init__(self, teacher, groups, rank=64):
        super().__init__()
        self.groups = groups
        self.attention = nn.ModuleList(copy.deepcopy(teacher.layers[4 * g + 3]) for g in range(8))
        self.embedding = copy.deepcopy(teacher.embed_tokens)
        self.norm = copy.deepcopy(teacher.norm)
        self.bank = skip.SkipBank(self.embedding.weight.shape[1], rank, "state").to(
            self.embedding.weight.device
        )
        for group in groups:
            for gate in group[0].gates:
                for key in ("A_log", "dt_bias"):
                    value = getattr(gate, key)
                    delattr(gate, key)
                    gate.register_parameter(key, nn.Parameter(value.detach().clone()))
        trainable(self)
        self.train()

    def parts(self):
        return {
            "loop": list(self.groups.parameters()),
            "attention": list(self.attention.parameters()),
            "tied": list(self.embedding.parameters()) + list(self.norm.parameters()),
            "bridge": list(self.bank.parameters()),
        }

    def forward(self, ids, valid, mask, rope, state, routes, *, capture=False):
        from occ_distill.models.blocks import gdn_forward, block_forward

        requested = route_map(routes)
        weight = self.embedding.weight
        h = F.embedding(ids.to(weight.device), weight).to(torch.bfloat16)
        outputs, visits = [], {}
        for g, blocks in enumerate(self.groups):
            cell = blocks[0]
            x0 = h
            for d in range(3):
                if d:
                    h = torch.lerp(h, x0, cell.input_mix[d - 1].to(h.dtype).tanh())
                if d == requested.get(g):
                    if capture:
                        old = h
                        h = cell._iterate(h, d, state, valid, gdn_forward)
                        visits[g] = (h.float() - old.float()).detach()
                    else:
                        old = h
                        h = self.bank((g, d), h, x0)
                        visits[g] = h.float() - old.float()
                else:
                    h = cell._iterate(h, d, state, valid, gdn_forward)
            outputs.append(h)
            h = block_forward(self.attention[g], h, state, valid, mask, rope)
        expected = 24 if capture else 24 - len(routes)
        if len(state.recurrent) != expected or (
            not capture and any(4 * g + d in state.recurrent for g, d in routes)
        ):
            raise RuntimeError("Unexpected recurrent history")
        return self.norm(h), outputs, visits


def logits_with_tied_head(h, ref, weight, teacher_weight, labels, total, *, tile=64):
    """Analytic KL gradient at pre-softmax scores, including the shared output matrix."""
    n = labels.numel()
    if h.size(0) != 1 or total < 1 or n > h.shape[1]:
        raise ValueError("Unexpected logits geometry")
    projection = F.linear(h[0, :n], weight)
    grad = torch.empty_like(projection) if torch.is_grad_enabled() else None
    kl = ce = 0.0
    with torch.no_grad():
        for j in range(0, n, tile):
            area = slice(j, min(j + tile, n))
            logq = projection[area].float().log_softmax(-1)
            logp = F.linear(ref[0, area], teacher_weight).float().log_softmax(-1)
            p = logp.exp()
            kl += float((p * (logp - logq)).sum()) / total
            ce += float(F.nll_loss(logq, labels[0, area], reduction="sum")) / total
            if grad is not None:
                grad[area].copy_((logq.exp() - p) / total)
    return projection, grad, kl, ce


def verify_grads(parts, short):
    for name, params in parts.items():
        values = [p.grad.detach().square().sum() for p in params if p.grad is not None]
        if name == "bridge" and not short:
            continue
        if not values or not float(torch.stack(values).sum()) > 0:
            raise RuntimeError("No gradient for " + name)
