"""Frozen fast export of a relaxed Loop cell. Never a training checkpoint.

Precompose the original BF16 core and its two frozen residuals at export.
The three code banks share the same scale within every channel group.
Ties are preserved exactly, and training still uses the original shared core.
No expanded matrices or per-token history are cached here.
"""

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models.loop_delta import DEFAULT_SCHEDULE, LoopLinear
from occ_distill.models.loop_core_int8 import RATIOS
from occ_distill.models.loop_partition import layouts, permitted


@torch.no_grad()
def fit_visits(base, offsets, scales, *, search=True):
    """Bounded search over a common scale. Includes the absmax reference."""
    if base.ndim != 2 or base.dtype != torch.bfloat16 or base.shape[1] % 64:
        raise ValueError("Expected group-aligned BF16 cores")
    n, k = base.shape
    if offsets.dtype != torch.int8 or offsets.shape != (2, n, k):
        raise ValueError("Incorrect signed offset codes")
    if scales.dtype != base.dtype or scales.shape != (2, n, k // 64):
        raise ValueError("Incorrect offset scales")
    root = base.reshape(1, -1, 64).float()
    correction = offsets.reshape(2, -1, 64).float() * scales.reshape(2, -1, 1).float()
    want = torch.cat([root, (root + correction).bfloat16().float()], 0)
    radius = want.abs().amax((0, 2), keepdim=True) / 127
    best = None
    for ratio in RATIOS if search else RATIOS[:1]:
        step = (radius * ratio).bfloat16().float()
        code = (want / step.clamp_min(torch.finfo(torch.float32).tiny)).round().clamp(-127, 127)
        error = ((code * step).bfloat16().float() - want).square().sum((0, 2), keepdim=True)
        if best is None:
            result, chosen, best = code, step, error
        else:
            better = error < best
            result = torch.where(better, code, result)
            chosen = torch.where(better, step, chosen)
            best = torch.minimum(best, error)
    return result.to(torch.int8).reshape(3, n, k), chosen.bfloat16().reshape(n, k // 64)


def materialize(code, step):
    return (code.reshape(-1, 64).float() * step.reshape(-1, 1).float()).bfloat16().reshape_as(code)


def project(x, code, step, name):
    """Common decoder for all three visits. Fallback only when explicitly selected."""
    m, n, k = x.shape[0], *code.shape
    if (
        x.ndim != 3
        or x.shape[1:] != (1, k)
        or step.shape != (n, k // 64)
        or x.dtype != torch.bfloat16
        or code.dtype != torch.int8
        or step.dtype != x.dtype
        or code.device != x.device
        or step.device != x.device
        or not code.is_contiguous()
        or not step.is_contiguous()
        or m not in (1, 8, 32)
        or not permitted(m, n, k, 64, name)
        or name == "legacy"
    ):
        raise ValueError("Unsupported compiled decoder")
    if not (x.is_cuda and torch.is_inference_mode_enabled()):
        raise RuntimeError("The fast path requires inference on CUDA")
    if name == "native":
        from occ_distill.models.loop_compiled_kernel import expand

        return F.linear(x, expand(code, step))
    from occ_distill.models.loop_partition_kernel import launch_compiled

    return launch_compiled(x.contiguous(), code, step, layouts(m)[name])


class CompiledProjection(nn.Module):
    """Irreversible weight-only format for an inference copy of one trained projection."""

    def __init__(self, source, *, search=True, fused=False):
        super().__init__()
        if (
            not isinstance(source, LoopLinear)
            or source.training
            or source.weight.requires_grad
            or source.group_size != 64
            or source.weight.dtype != torch.bfloat16
            or not torch.isfinite(source.weight).all()
            or not torch.isfinite(source.scales).all()
        ):
            raise ValueError("Expected frozen, finite Loop weights")
        n, k = source.weight.shape
        self.register_buffer("bank", source.codes.new_empty(3, n, k))
        self.register_buffer("step", torch.empty_like(source.scales[0]))
        self.fused = fused
        self.plan = {}
        for start in range(0, n, 128):
            r = slice(start, start + 128)
            q, s = fit_visits(
                source.weight[r], source.codes[:, r], source.scales[:, r], search=search
            )
            self.bank[:, r].copy_(q)
            self.step[r].copy_(s)
        common = (source.codes == 0).all(0)
        if not common.reshape(-1, 64).any(1).all():
            raise ValueError("Missing hard tie")
        if not self.bank.eq(self.bank[0]).all(0).logical_or(~common).all():
            raise ValueError("A hard tie was lost")
        if not torch.isfinite(self.step).all():
            raise ValueError("Invalid scale")
        self.eval()

    def install(self, by_batch):
        n, k = self.bank.shape[1:]
        if set(by_batch) != {1, 8, 32} or not all(
            name != "legacy" and permitted(b, n, k, 64, name) for b, name in by_batch.items()
        ):
            raise ValueError("Incomplete or unsafe decode plan")
        self.plan = dict(by_batch)

    def effective(self, depth):
        if type(depth) is not int or depth not in DEFAULT_SCHEDULE:
            raise ValueError("Unexpected visit")
        if self.fused and self.bank.is_cuda:
            from occ_distill.models.loop_compiled_kernel import expand

            return expand(self.bank[depth], self.step)
        return materialize(self.bank[depth], self.step)

    def forward(self, hidden, *, depth):
        if self.training or hidden.requires_grad:
            raise ValueError("Inference only")
        if type(depth) is not int or depth not in DEFAULT_SCHEDULE:
            raise ValueError("Unexpected visit")
        if (
            self.plan
            and hidden.ndim == 3
            and hidden.shape[1] == 1
            and hidden.shape[0] in self.plan
            and torch.is_inference_mode_enabled()
        ):
            return project(hidden, self.bank[depth], self.step, self.plan[hidden.shape[0]])
        return F.linear(hidden, self.effective(depth))
