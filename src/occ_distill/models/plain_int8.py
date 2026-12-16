"""Post-training quantization controls on the unchanged OCC architecture.

One code per scalar of each of the 144 original projections. The optional
common scale is purely an encoding choice and does not tie any coordinates.
No Loop weights, offsets or data-dependent activation statistics enter fitting.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models.tied_vocab import fit
from occ_distill.models.loop_compiled import project, materialize
from occ_distill.models.loop_core_int8 import RATIOS
from occ_distill.models.loop_partition import permitted


def _fit_joint(y):
    # Keep order and BF16 rounding identical to compiled Loop. The target here
    # is the original weight, without an intermediate quantization of offsets.
    y = torch.stack(y).reshape(3, -1, 64).float()
    radius = y.abs().amax((0, 2), keepdim=True) / 127
    best = None
    for ratio in RATIOS:
        step = (radius * ratio).bfloat16().float()
        code = (y / step.clamp_min(torch.finfo(torch.float32).tiny)).round().clamp(-127, 127)
        loss = ((code * step).bfloat16().float() - y).square().sum((0, 2), keepdim=True)
        if best is None:
            result, scale, best = code, step, loss
        else:
            win = loss < best
            result = torch.where(win, code, result)
            scale = torch.where(win, step, scale)
            best = torch.minimum(best, loss)
    return result.to(torch.int8), scale.bfloat16()


@torch.no_grad()
def encode_three(weights, *, common):
    if type(common) is not bool or len(weights) != 3 or weights[0].ndim != 2:
        raise ValueError("Expected three matrices and an explicit scale policy")
    n, k = weights[0].shape
    if (
        not n
        or not k
        or k % 64
        or any(
            x.shape != (n, k)
            or x.device != weights[0].device
            or x.dtype != torch.bfloat16
            or x.requires_grad
            or not torch.isfinite(x).all()
            for x in weights
        )
    ):
        raise ValueError("Expected frozen, finite BF16 matrices of the same shape")
    codes = weights[0].new_empty((3, n, k), dtype=torch.int8)
    scales = weights[0].new_empty((1 if common else 3, n, k // 64))
    for start in range(0, n, 128):
        r = slice(start, start + 128)
        tile = [x[r] for x in weights]
        if common:
            a, b = _fit_joint(tile)
            codes[:, r].copy_(a.view_as(codes[:, r]))
            scales[:, r].copy_(b.view_as(scales[:, r]))
        else:
            for depth, w in enumerate(tile):
                a, b = fit(w)
                codes[depth, r].copy_(a)
                scales[depth, r].copy_(b)
    if not torch.isfinite(scales).all():
        raise ValueError("Nonfinite quantization step")
    return codes, scales


class PlainProjection(nn.Module):
    """One linear map in one original layer. Shares only a scale if requested."""

    def __init__(self, bank, step, *, plan=None):
        super().__init__()
        if (
            bank.ndim != 2
            or bank.dtype != torch.int8
            or not bank.numel()
            or bank.shape[1] % 64
            or not bank.is_contiguous()
            or step.dtype != torch.bfloat16
            or not step.is_contiguous()
            or step.shape != (bank.shape[0], bank.shape[1] // 64)
            or bank.device != step.device
            or step.requires_grad
        ):
            raise ValueError("Invalid INT8 map")
        if plan is not None and (
            set(plan) != {1, 8, 32}
            or not bank.is_cuda
            or any(
                name == "legacy" or not permitted(batch, *bank.shape, 64, name)
                for batch, name in plan.items()
            )
        ):
            raise ValueError("Unknown INT8 decoder configuration")
        self.register_buffer("bank", bank)
        self.register_buffer("step", step)
        self.plan = dict(plan) if plan is not None else {}
        self.out_features, self.in_features = bank.shape
        self.eval()

    def effective(self):
        if self.plan:
            from occ_distill.models.loop_compiled_kernel import expand

            return expand(self.bank, self.step)
        return materialize(self.bank, self.step)

    def forward(self, hidden):
        if self.training or hidden.requires_grad:
            raise ValueError("Post-training controls are inference-only")
        if (
            self.plan
            and hidden.ndim == 3
            and hidden.shape[1] == 1
            and hidden.shape[0] in self.plan
            and torch.is_inference_mode_enabled()
        ):
            return project(hidden, self.bank, self.step, self.plan[hidden.shape[0]])
        return F.linear(hidden, self.effective())
