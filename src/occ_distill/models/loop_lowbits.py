"""Weight-only export with a shared residue and three private quotients per INT16.

The code of visit d is stride * quotient[d] + residue, with a BF16
scale per 64 columns, shared by all visits. No activation quantization.
"""

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models.loop_delta import DEFAULT_SCHEDULE, LoopLinear
from occ_distill.models.loop_partition import layouts, permitted

RATIOS = (1.0, 0.96, 0.90, 0.84, 0.78, 0.72, 1.06)


def _bits(common):
    if type(common) is not int or common not in (1, 4):
        raise ValueError("Unsupported bit allocation")
    return (16 - common) // 3


def _visit(depth):
    if type(depth) is not int or depth not in DEFAULT_SCHEDULE:
        raise ValueError("Unexpected visit")


def unpack(word, depth, *, common=1):
    """Shift a signed int16, then mask explicitly to remove sign extension."""
    _visit(depth)
    bits = _bits(common)
    if word.dtype != torch.int16:
        raise ValueError("Expected signed INT16 storage")
    q = (word >> (common + bits * depth)) & ((1 << bits) - 1)
    return ((q - (1 << (bits - 1))) << common) + (word & ((1 << common) - 1))


def sensitivity(moments, mode):
    if moments.ndim != 2 or moments.shape[0] != 3 or not moments.is_floating_point():
        raise ValueError("Expected a second moment per visit and input column")
    if mode not in ("joint", "first", "uniform"):
        raise ValueError("Unknown moment selection")
    moment = moments.float()
    if not torch.isfinite(moment).all() or (moment < 0).any():
        raise ValueError("Invalid activation moment")
    if mode == "uniform":
        return torch.ones_like(moment)
    scale = moment.mean(1, keepdim=True)
    if not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Empty visit")
    relative = 0.1 + 0.9 * moment / scale
    return relative if mode == "joint" else relative[:1].expand_as(relative)


@torch.no_grad()
def fit_visits(base, offsets, scales, importance, *, common=1, search=True):
    """Bounded search over scales and all residues, rounding private quotients.

    Objective uses the actual BF16-expanded coefficients. Keeping the common
    scale also preserves the original exact ties across the three visits.
    """
    bits = _bits(common)
    if base.ndim != 2 or base.dtype != torch.bfloat16 or base.shape[1] % 64:
        raise ValueError("Expected group-aligned BF16 cores")
    n, k = base.shape
    if offsets.dtype != torch.int8 or offsets.shape != (2, n, k):
        raise ValueError("Incorrect signed offset codes")
    if scales.dtype != base.dtype or scales.shape != (2, n, k // 64):
        raise ValueError("Incorrect offset scales")
    if importance.shape != (3, k) or importance.dtype != torch.float32:
        raise ValueError("Incorrect column importance")
    root = base.reshape(1, n, -1, 64).float()
    correction = offsets.reshape(2, n, -1, 64).float() * scales.unsqueeze(-1).float()
    target = torch.cat([root, (root + correction).bfloat16().float()], 0)
    stride, center = 1 << common, 1 << (bits - 1)
    radius = target.abs().amax((0, 3), keepdim=True) / (stride * center - 1)
    importance = importance.reshape(3, 1, -1, 64)
    best = None
    for ratio in RATIOS if search else RATIOS[:1]:
        step = (radius * ratio).bfloat16().float()
        unit = target / step.clamp_min(torch.finfo(torch.float32).tiny)
        error = None
        for r in range(stride):
            q = ((unit - r) / stride).round().clamp(-center, center - 1)
            approx = ((q * stride + r) * step).bfloat16().float()
            loss = ((target - approx).square() * importance).sum(0)
            a, b, c = (q.to(torch.int32) + center).unbind(0)
            w = ((a << common) | (b << (common + bits)) | (c << (common + 2 * bits)) | r).short()
            if error is None:
                error, word = loss, w
            else:
                word = torch.where(loss < error, w, word)
                error = torch.minimum(error, loss)
        group_loss = error.sum(-1, keepdim=True)
        if best is None:
            best, chosen, result = group_loss, step[0], word
        else:
            better = group_loss < best
            chosen = torch.where(better, step[0], chosen)
            result = torch.where(better, word, result)
            best = torch.minimum(best, group_loss)
    return result.reshape(n, k), chosen.bfloat16().reshape(n, k // 64)


def materialize(word, step, depth, *, common=1):
    code = unpack(word, depth, common=common).reshape(-1, 64)
    return (code.float() * step.reshape(-1, 1).float()).bfloat16().reshape_as(word)


def project(x, word, step, depth, name):
    """Only the one-bit shared residue is enabled for fused inference."""
    _visit(depth)
    n, k = word.shape
    if (
        x.ndim != 3
        or x.shape[1:] != (1, k)
        or step.shape != (n, k // 64)
        or x.dtype != torch.bfloat16
        or word.dtype != torch.int16
        or step.dtype != x.dtype
        or word.device != x.device
        or step.device != x.device
        or not word.is_contiguous()
        or not step.is_contiguous()
        or x.shape[0] not in (1, 8, 32)
        or not permitted(x.shape[0], n, k, 64, name)
        or name == "legacy"
    ):
        raise ValueError("Unsupported shared-residue decoder")
    if not (x.is_cuda and torch.is_inference_mode_enabled()):
        raise RuntimeError("The fast path requires inference on CUDA")
    if name == "native":
        from occ_distill.models.loop_lowbits_kernel import expand

        return F.linear(x, expand(word, step, depth))
    from occ_distill.models.loop_partition_kernel import launch_lowbits

    return launch_lowbits(x.contiguous(), word, step, depth, layouts(x.shape[0])[name])


class ResidueProjection(nn.Module):
    """Lossy frozen layer with two data buffers only, never a training replacement."""

    def __init__(self, source, moments, *, mode="joint", common=1, search=True, fused=False):
        super().__init__()
        _bits(common)
        if (
            not isinstance(source, LoopLinear)
            or source.training
            or source.weight.requires_grad
            or source.group_size != 64
            or source.weight.dtype != torch.bfloat16
            or not torch.isfinite(source.weight).all()
            or not torch.isfinite(source.scales).all()
            or (source.scales < 0).any()
            or (fused and common != 1)
        ):
            raise ValueError("Expected frozen, finite Loop weights and a usable format")
        n, k = source.weight.shape
        importance = sensitivity(moments.to(source.weight.device), mode)
        self.register_buffer("word", source.weight.new_empty((n, k), dtype=torch.int16))
        self.register_buffer("step", torch.empty_like(source.scales[0]))
        self.fused, self.common = fused, common
        self.plan = {}
        for start in range(0, n, 128):
            r = slice(start, start + 128)
            q, s = fit_visits(
                source.weight[r],
                source.codes[:, r],
                source.scales[:, r],
                importance,
                common=common,
                search=search,
            )
            self.word[r].copy_(q)
            self.step[r].copy_(s)
        tied = (source.codes == 0).all(0)
        if not tied.reshape(-1, 64).any(1).all():
            raise ValueError("Missing hard tie")
        first = unpack(self.word, 0, common=common)
        for d in (1, 2):
            if (tied & (unpack(self.word, d, common=common) != first)).any():
                raise ValueError("A hard tie was lost")
        if not torch.isfinite(self.step).all():
            raise ValueError("Invalid scale")
        self.eval()

    def install(self, by_batch):
        n, k = self.word.shape
        if (
            self.common != 1
            or set(by_batch) != {1, 8, 32}
            or not all(
                name != "legacy" and permitted(b, n, k, 64, name) for b, name in by_batch.items()
            )
        ):
            raise ValueError("Incomplete or unsafe decode plan")
        self.plan = dict(by_batch)

    def effective(self, depth):
        _visit(depth)
        if self.fused and self.word.is_cuda:
            from occ_distill.models.loop_lowbits_kernel import expand

            return expand(self.word, self.step, depth)
        return materialize(self.word, self.step, depth, common=self.common)

    def forward(self, hidden, *, depth):
        if self.training or hidden.requires_grad:
            raise ValueError("Inference only")
        _visit(depth)
        if (
            self.plan
            and hidden.ndim == 3
            and hidden.shape[1] == 1
            and hidden.shape[0] in self.plan
            and torch.is_inference_mode_enabled()
        ):
            return project(hidden, self.word, self.step, depth, self.plan[hidden.shape[0]])
        return F.linear(hidden, self.effective(depth))
