"""Calibrate a fixed missing visit on complete student trajectories, never token by token."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from occ_distill.models.loop_delta import DEFAULT_SCHEDULE


class ResidualMoments:
    """Normal equations for a ridge fit to the missing residual with unpenalized intercept."""

    def __init__(self, width, device):
        if width < 1:
            raise ValueError("Nonpositive width")
        self.width = width
        self.n = 0
        self.sx = torch.zeros(width, dtype=torch.float64, device=device)
        self.sy = torch.zeros_like(self.sx)
        self.xx = torch.zeros((width, width), dtype=torch.float64, device=device)
        self.xy = torch.zeros_like(self.xx)
        self.yy = torch.zeros((), dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, source, final):
        if (
            source.shape != final.shape
            or source.ndim < 2
            or source.shape[-1] != self.width
            or not source.numel()
        ):
            raise ValueError("Bad activation pair")
        x = source.reshape(-1, self.width).double()
        y = final.reshape_as(x).double() - x
        self.sx.add_(x.sum(0))
        self.sy.add_(y.sum(0))
        self.xx.addmm_(x.T, x)
        self.xy.addmm_(x.T, y)
        self.yy.add_(y.square().sum())
        self.n += x.shape[0]

    @torch.no_grad()
    def fit(self, *, regularization=0.01, dtype=torch.bfloat16):
        if (
            self.n <= self.width
            or not 0 < regularization <= 1
            or not torch.is_floating_point(self.yy)
        ):
            raise ValueError("Insufficient calibration or invalid regularization")
        xx = self.xx - torch.outer(self.sx, self.sx) / self.n
        xy = self.xy - torch.outer(self.sx, self.sy) / self.n
        amount = regularization * xx.diagonal().mean()
        if not (math.isfinite(float(amount)) and amount > 0):
            raise ValueError("Degenerate source")
        normal = xx.clone()
        normal.diagonal().add_(amount)
        w = torch.cholesky_solve(xy, torch.linalg.cholesky(normal))
        b = (self.sy - self.sx @ w) / self.n
        weight = w.T.to(dtype).contiguous()
        bias = b.to(dtype)
        if not bool(torch.isfinite(weight).all() and torch.isfinite(bias).all()):
            raise ValueError("Nonfinite fit")
        # Score the exported coefficients, before the final output rounding.
        wc = weight.T.double()
        bc = bias.double()
        error = (
            self.yy
            + (wc * (self.xx @ wc - 2 * self.xy)).sum()
            + 2 * (bc @ (self.sx @ wc - self.sy))
            + self.n * bc.square().sum()
        )
        if not math.isfinite(float(error)) or error < -1e-8 * self.yy or error > self.yy * 1.0001:
            raise ValueError("Invalid least-squares residual")
        return {"weight": weight, "bias": bias}, dict(
            rows=self.n,
            width=self.width,
            penalty=float(amount),
            normalized_residual=float(error.clamp_min(0) / self.yy.clamp_min(1e-30)),
        )


class VisitSubstitution(nn.Module):
    """Replace one entire visit including its input mixing; the other two keep original indices."""

    block_type = "linear_attention"

    def __init__(self, cell, *, skip=None, coefficients=None, collect=None):
        super().__init__()
        if tuple(cell.schedule) != DEFAULT_SCHEDULE:
            raise ValueError("Requires the intact three-visit cell")
        if skip is not None and (type(skip) is not int or skip not in DEFAULT_SCHEDULE):
            raise ValueError("Invalid visit index")
        if collect is not None and (skip is not None or len(collect) != 3):
            raise ValueError("Fit only on unmodified trajectories")
        if coefficients is not None:
            if skip is None or set(coefficients) != {"weight", "bias"}:
                raise ValueError("Missing or unexpected correction tensors")
            w, b = coefficients["weight"], coefficients["bias"]
            if (
                b.ndim != 1
                or tuple(w.shape) != (b.numel(), b.numel())
                or b.dtype != w.dtype
                or not b.is_floating_point()
                or not bool(torch.isfinite(w).all() and torch.isfinite(b).all())
            ):
                raise ValueError("Corrupt coefficients")
        else:
            w = b = None
        self.register_buffer("weight", w)
        self.register_buffer("bias", b)
        self.cell = cell
        self.skip = skip
        self.collect = collect

    def loop(self, hidden, cache, valid, scan):
        initial = hidden
        for depth in DEFAULT_SCHEDULE:
            if depth == self.skip:
                if self.weight is not None:
                    residual = F.linear(hidden.to(self.weight.dtype), self.weight, self.bias)
                    hidden = hidden + residual.to(hidden.dtype)
                continue
            before = hidden
            if depth:
                mix = self.cell.input_mix[depth - 1].to(hidden.dtype).tanh()
                hidden = torch.lerp(hidden, initial, mix)
            hidden = self.cell._iterate(hidden, depth, cache, valid, scan)
            if self.collect is not None:
                # The design has no padding. A masked token must never be fit.
                self.collect[depth].update(before, hidden)
        return hidden

    def forward(self, hidden, position_embeddings=None, attention_mask=None, cache=None):
        if cache is not None and hasattr(cache, "decode"):
            from occ_distill.evaluation.engine import inference_gdn as scan
        else:
            from occ_distill.models.blocks import gdn_forward as scan
        if (
            self.collect is not None
            and attention_mask is not None
            and not bool(attention_mask.all())
        ):
            raise ValueError("Padded calibration input")
        return self.loop(hidden, cache, attention_mask, scan)
