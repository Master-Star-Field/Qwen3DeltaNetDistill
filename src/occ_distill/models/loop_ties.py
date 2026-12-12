"""Pack partially tied recurrent projections without reducing width or state.

Every row is partitioned in consecutive blocks of 64. One bitmap is shared by
both residuals. A set bit means that all visits use the same BF16 coefficient.
Only residual codes at clear bits are physically present. This is a storage
format; dense() is the unpacking reference, not a claim about decoding speed.
"""

from dataclasses import dataclass

import torch

from occ_distill.models.loop_delta import LoopLinear, reference_expand


@dataclass(frozen=True)
class TiedProjection:
    base: torch.Tensor
    mask: torch.Tensor
    residual: torch.Tensor
    scales: torch.Tensor

    def tensors(self):
        return self.base, self.mask, self.residual, self.scales

    def bytes(self):
        return sum(t.numel() * t.element_size() for t in self.tensors())

    def dense(self):
        """Decode every block independently. Mask bit zero is the first column."""
        n, k = self.base.shape
        q = n * k // 64
        if (
            k % 64
            or self.base.dtype != torch.bfloat16
            or self.mask.shape != (q, 8)
            or self.mask.dtype != torch.uint8
            or self.residual.ndim != 3
            or self.residual.shape[:2] != (2, q)
            or not 1 <= self.residual.size(2) < 64
            or self.residual.dtype != torch.int8
            or self.scales.shape != (2, n, k // 64)
            or self.scales.dtype != self.base.dtype
            or any(t.device != self.base.device or not t.is_contiguous() for t in self.tensors())
        ):
            raise ValueError("Invalid tied projection")
        free = self.residual.size(2)
        offsets = torch.arange(8, dtype=torch.uint8, device=self.base.device)
        live = ((self.mask[..., None] >> offsets) & 1).view(-1, 64) == 0
        if not (live.sum(1) == free).all():
            raise ValueError("Mask popcount mismatch")
        index = live.cumsum(1) - 1
        values = self.residual.gather(2, index.clamp_min_(0).unsqueeze(0).expand(2, -1, -1))
        values.masked_fill_(~live.unsqueeze(0), 0)
        return values.view(2, n, k)

    @torch.no_grad()
    def restore(self, layer):
        if (
            not isinstance(layer, LoopLinear)
            or layer.group_size != 64
            or layer.training
            or layer.weight.requires_grad
            or layer.weight.shape != self.base.shape
            or layer.weight.dtype != torch.bfloat16
            or layer.weight.device != self.base.device
        ):
            raise ValueError("Need a matching inference-only projection")
        values = self.dense()
        layer.weight.copy_(self.base)
        layer.scales.copy_(self.scales)
        layer.codes.copy_(values)


def importance(moments, kind):
    if (
        moments.ndim != 2
        or moments.size(0) != 3
        or moments.size(1) % 64
        or not moments.is_floating_point()
        or not torch.isfinite(moments).all()
        or (moments < 0).any()
        or not (moments.sum(1) > 0).all()
    ):
        raise ValueError("Bad activation second moments")
    x = moments.float()
    if kind == "plain":
        return torch.ones_like(x)
    if kind != "input":
        raise ValueError("Unknown tie scoring")
    return 0.1 + 0.9 * x / x.mean().clamp_min(1.0e-30)


def centers(values, scale):
    """Least squared displacement for a shared BF16 coefficient, with diagonal costs."""
    if values.ndim != 3 or values.size(0) != 3 or scale.shape != (3, values.size(2)):
        raise ValueError("Invalid projections or channel costs")
    weights = scale[:, None, :]
    diff = values.float() - values[0].float()
    mean = (values[0].float() + (weights * diff).sum(0) / weights.sum(0)).bfloat16()
    error = ((values.float() - mean.float()).square() * weights).sum(0)
    return mean, error


@torch.no_grad()
def encode(layer, moments, kind, count, *, tile=256):
    if (
        not isinstance(layer, LoopLinear)
        or layer.group_size != 64
        or layer.training
        or layer.weight.requires_grad
        or layer.weight.dtype != torch.bfloat16
        or type(count) is not int
        or not 1 <= count < 64
        or type(tile) is not int
        or tile <= 0
        or moments.device != layer.weight.device
        or moments.shape != (3, layer.weight.shape[1])
    ):
        raise ValueError("Expected a calibrated frozen projection and count between 1 and 63")
    n, k = layer.weight.shape
    q = n * k // 64
    scale = importance(moments, kind)
    dest = TiedProjection(
        torch.empty_like(layer.weight),
        torch.empty(q, 8, device=scale.device, dtype=torch.uint8),
        torch.empty(2, q, 64 - count, device=scale.device, dtype=torch.int8),
        layer.scales.detach().clone(),
    )
    bit = 1 << torch.arange(8, dtype=torch.int32, device=scale.device)
    totals = torch.zeros(4, dtype=torch.float64, device=scale.device)
    weights = importance(moments, "input")[:, None, :]
    for begin in range(0, n, tile):
        end = min(n, begin + tile)
        rows = slice(begin, end)
        ids = slice(begin * k // 64, end * k // 64)
        base = layer.weight[rows]
        codes = layer.codes[:, rows]
        values = torch.stack(
            [base] + [reference_expand(base, codes[d], layer.scales[d, rows], 64) for d in range(2)]
        )
        cand, loss = centers(values, scale)
        idx = torch.argsort(loss.view(-1, 64), dim=1, stable=True)[:, :count]
        chosen = torch.zeros_like(loss, dtype=torch.bool).view(-1, 64).scatter_(1, idx, True)
        # Sorting by column after compaction keeps the unpacker independent of ranking.
        live_columns = torch.arange(64, dtype=torch.int32, device=base.device)[None, :]
        pos = (live_columns + 64 * chosen.int()).sort(1).values[:, : 64 - count].long()
        dest.mask[ids].copy_((chosen.view(-1, 8, 8).int() * bit).sum(2).byte())
        dest.residual[:, ids].copy_(codes.reshape(2, -1, 64).gather(2, pos[None].expand(2, -1, -1)))
        use = chosen.view_as(base)
        dest.base[rows].copy_(torch.where(use, cand, base))
        same = (values[1] == values[0]) & (values[2] == values[0])
        estimate = (values.float() - cand.float()).square() * weights
        totals += torch.stack(
            [
                same.sum(),
                (same | use).sum(),
                (estimate * use).sum(dtype=torch.float64),
                (values.float().square() * weights).sum(dtype=torch.float64),
            ]
        )
    before, after, err, energy = totals.tolist()
    if not energy > 0 or not torch.isfinite(totals).all():
        raise ValueError("Invalid displacement or zero-weight matrix")
    if dest.bytes() != n * k * 2 + q * (8 + 2 * (64 - count) + 4):
        raise AssertionError("Wrong packed storage size")
    return dest, dict(
        coordinates=n * k,
        previous=int(before),
        shared=int(after),
        forced=q * count,
        weighted_error=err,
        weighted_energy=energy,
        packed_bytes=dest.bytes(),
    )
