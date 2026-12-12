"""An opt-in, inference-only INT8 table shared by token lookup and full-vocabulary scores.

This does not change any loop projection or tie the scores to a restricted vocabulary.
The serving path never restores the full BF16 table and retains no second copy.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models.loop_core_int8 import RATIOS
from occ_distill.models.loop_partition import Layout

GROUP = 64
CHUNK = 2048
SHAPE = (248320, 2560)
SAVING = SHAPE[0] * SHAPE[1] * (GROUP - 2) // GROUP


def unpack(bank, step):
    return (bank.reshape(-1, GROUP).float() * step.reshape(-1, 1).float()).bfloat16().view_as(bank)


@torch.no_grad()
def fit(weight, search=True):
    """Include pure absmax in a finite search scored after BF16 rounding."""
    if (
        weight.ndim != 2
        or weight.shape[1] % GROUP
        or weight.dtype != torch.bfloat16
        or not weight.numel()
    ):
        raise ValueError("BF16 rows must contain whole groups of 64")
    y = weight.reshape(-1, GROUP).float()
    step = y.abs().amax(1, keepdim=True) / 127
    best = None
    for ratio in RATIOS if search else RATIOS[:1]:
        s = (step * ratio).bfloat16().float()
        q = (y / s.clamp_min(torch.finfo(torch.float32).tiny)).round().clamp(-127, 127)
        loss = ((s * q).bfloat16().float() - y).square().sum(1, keepdim=True)
        if best is None:
            code, scale, best = q, s, loss
        else:
            win = loss < best
            code = torch.where(win, q, code)
            scale = torch.where(win, s, scale)
            best = torch.minimum(best, loss)
    return code.to(torch.int8).view_as(weight), scale.bfloat16().view(weight.shape[0], -1)


class FrozenVocabulary(nn.Module):
    """One buffer pair for the two directions of the original shared table."""

    def __init__(self, source: nn.Embedding, *, fused=False):
        super().__init__()
        if (
            not isinstance(source, nn.Embedding)
            or source.weight.requires_grad
            or source.training
            or source.max_norm is not None
            or source.weight.dtype != torch.bfloat16
            or source.embedding_dim % GROUP
            or not source.weight.numel()
            or (fused and not source.weight.is_cuda)
        ):
            raise ValueError("Expected a frozen, unmodified BF16 embedding table")
        self.fused = fused
        self.num_embeddings, self.embedding_dim = source.weight.shape
        self.padding_idx = source.padding_idx
        self.register_buffer(
            "bank",
            torch.empty_like(
                source.weight, dtype=torch.int8, memory_format=torch.contiguous_format
            ),
        )
        self.register_buffer(
            "step", source.weight.new_empty((self.num_embeddings, self.embedding_dim // GROUP))
        )
        for start in range(0, self.num_embeddings, CHUNK):
            r = slice(start, start + CHUNK)
            w = source.weight[r]
            if not torch.isfinite(w).all():
                raise ValueError("Nonfinite input table")
            q, s = fit(w)
            self.bank[r].copy_(q)
            self.step[r].copy_(s)
        if not torch.isfinite(self.step).all():
            raise ValueError("Nonfinite fitted scales")
        self.eval()

    def forward(self, ids):
        if (
            self.training
            or ids.dtype not in (torch.int32, torch.int64)
            or ids.device != self.bank.device
        ):
            raise ValueError("Invalid frozen embedding lookup")
        idx = ids.reshape(-1)
        if self.fused and idx.numel():
            from occ_distill.models.tied_vocab_kernel import lookup

            out = lookup(idx.contiguous(), self.bank, self.step)
        else:
            out = unpack(self.bank.index_select(0, idx), self.step.index_select(0, idx))
        return out.reshape(*ids.shape, self.embedding_dim)

    def project(self, x):
        if (
            self.training
            or x.requires_grad
            or x.dtype != torch.bfloat16
            or x.shape[-1] != self.embedding_dim
            or x.device != self.bank.device
        ):
            raise ValueError("Expected a frozen BF16 input for full logits")
        flat = x.reshape(-1, self.embedding_dim)
        if not self.fused:
            return F.linear(x, unpack(self.bank, self.step))
        if not 1 <= len(flat) <= 64:
            raise ValueError("Project between 1 and 64 positions per full-vocabulary call")
        from occ_distill.models.loop_partition_kernel import launch_compiled

        m = len(flat)
        # Keep a single reduction per token and output row. No split-K scratch.
        n = 1 << (m - 1).bit_length()
        if n > m:
            flat = F.pad(flat, (0, 0, 0, n - m))
        layout = Layout(4, 1024, 1, 4) if n == 1 else Layout(32, 128, 1, 4)
        scores = launch_compiled(flat.contiguous(), self.bank, self.step, layout)
        return scores[:m].reshape(*x.shape[:-1], self.num_embeddings)


def tied_scores(table, x):
    if isinstance(table, FrozenVocabulary):
        return table.project(x)
    return F.linear(x, table.weight)
