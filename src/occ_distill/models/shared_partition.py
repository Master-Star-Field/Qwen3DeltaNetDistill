"""Frozen shared buffer decoder, independently switchable on a loaded network."""

import torch
from torch import nn

from occ_distill.models.loop_partition import layouts, permitted
from occ_distill.models.shared_corrections import SharedProjection, expand_reference


def tile(anchor, delta, steps, depth):
    """Portable pairwise unpacking, with the same indices as the tiled kernel."""
    if type(depth) is not int or depth not in (0, 1, 2):
        raise ValueError("Invalid pass")
    n, k = anchor.shape
    weights = anchor.reshape(n, k // 64, 64).float() * steps[0, :, :, None].float()
    if depth:
        lo = delta[depth - 1].int()
        hi = delta[2].int() >> (4 * (depth - 1))
        even = (lo & 15) | ((hi & 3) << 4)
        odd = (lo >> 4) | ((hi & 12) << 2)
        signed = (torch.stack([even, odd], dim=-1) ^ 32) - 32
        weights = (
            weights + signed.reshape(n, k // 64, 64).float() * steps[depth, :, :, None].float()
        )
    return weights.reshape(n, k).bfloat16()


def portable(x, anchor, delta, steps, depth, name):
    """Simulate tail masks and the block order without Triton or a GPU."""
    n, k = anchor.shape
    m = x.shape[0]
    if (
        x.shape != (m, 1, k)
        or x.dtype != torch.bfloat16
        or m not in (1, 8, 32)
        or name not in layouts(m)
        or not permitted(m, n, k, 64, name)
    ):
        raise ValueError("Invalid partition simulation")
    spec = layouts(m)[name]
    partial = x.new_zeros((spec.shards, m, n), dtype=torch.float32)
    width = spec.columns
    for p in range(spec.shards):
        for i in range(p * width, k, width * spec.shards):
            j = min(i + width, k)
            w = tile(
                anchor[:, i:j], delta[:, :, i // 2 : j // 2], steps[:, :, i // 64 : j // 64], depth
            )
            partial[p] += x[:, 0, i:j].float() @ w.float().T
    return partial.sum(0).bfloat16()[:, None]


class PartitionedShared(SharedProjection):
    """Only decode changes. Refer to the exact same storage, without repacking."""

    def __init__(self, parent, plan):
        nn.Module.__init__(self)
        if type(parent) is not SharedProjection or not parent.fused or parent.training:
            raise ValueError("Expected fused frozen shared projection")
        n, k = parent.anchor.shape
        self.fast = {}
        for m in (1, 8, 32):
            name = plan[m, n, k, 64]
            if name not in layouts(m) or not permitted(m, n, k, 64, name):
                raise ValueError("Incompatible shared layout")
            self.fast[m] = name
        for key in ("anchor", "delta", "steps"):
            self.register_buffer(key, getattr(parent, key))
        self.fused = True
        self.eval()

    def forward(self, hidden, *, depth):
        if self.training or hidden.requires_grad:
            raise ValueError("Inference only")
        if hidden.ndim == 3 and hidden.shape[1] == 1 and len(hidden) in self.fast:
            from occ_distill.models.shared_partition_kernel import decode

            return decode(
                hidden, self.anchor, self.delta, self.steps, depth, self.fast[len(hidden)]
            )
        return super().forward(hidden, depth=depth)

    @torch.inference_mode()
    def verify(self, generator):
        from occ_distill.models.shared_partition_kernel import dump

        checks = []
        for depth in (0, 1, 2):
            weight = expand_reference(self.anchor, self.delta, self.steps, depth)
            if not torch.equal(weight, dump(self.anchor, self.delta, self.steps, depth)):
                raise ValueError("Shared pair unpacking mismatch")
            for m in (1, 8, 32):
                x = torch.randn(
                    m,
                    1,
                    weight.shape[1],
                    dtype=torch.bfloat16,
                    device=weight.device,
                    generator=generator,
                )
                ref = torch.nn.functional.linear(x, weight).float()
                out = self(x, depth=depth).float()
                error = ((out - ref).norm() / ref.norm().clamp_min(1.0e-12)).item()
                if not 0 <= error <= 0.003:
                    raise ValueError("Shared partition projection mismatch")
                checks.append(dict(depth=depth, batch=m, error=error, layout=self.fast[m]))
        return checks
