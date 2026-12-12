"""W6A16 inference on the seven linear maps of a full-attention layer.

No fitting on activations. One signed BF16-rounded step per 64 columns, with
four six-bit integers stored in three bytes. The original matrix is released.
"""

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models.loop_core_int8 import RATIOS
from occ_distill.models.loop_partition import permitted

SHAPES = {
    "self_attn.q_proj": (8192, 2560),
    "self_attn.k_proj": (1024, 2560),
    "self_attn.v_proj": (1024, 2560),
    "self_attn.o_proj": (2560, 4096),
    "mlp.gate_proj": (9216, 2560),
    "mlp.up_proj": (9216, 2560),
    "mlp.down_proj": (2560, 9216),
}
# Reuse the precommitted plan from run 13 where the shapes match.
# The shorter K and V projections have their own fixed partition.
BATCHES = (1, 8, 32)
PLAN = {
    (8192, 2560): ("row8", "n32", "n16"),
    (1024, 2560): ("row8", "n32s8", "n32s8"),
    (2560, 4096): ("row1", "n32s8", "n64s8"),
    (9216, 2560): ("row8", "n32", "n16"),
    (2560, 9216): ("row2", "n32s8", "n64s8"),
}
COUNT = 8 * sum(n * k for n, k in SHAPES.values())
SAVED = COUNT * (128 - 48 - 2) // 64


def _store(x):
    q = x.reshape(*x.shape[:-1], -1, 4).to(torch.uint8) & 63
    a, b, c, d = q.unbind(-1)
    return torch.stack((a | (d << 6), b | ((d & 12) << 4), c | ((d & 48) << 2)))


def store(x):
    if (
        x.ndim != 2
        or x.dtype != torch.int8
        or x.numel() == 0
        or x.shape[-1] % 4
        or (x < -32).any()
        or (x > 31).any()
    ):
        raise ValueError("Expected complete signed six-bit groups")
    return _store(x)


def unpack(bank):
    if bank.ndim != 3 or bank.shape[0] != 3 or bank.numel() == 0 or bank.dtype != torch.uint8:
        raise ValueError("Expected three byte planes")
    a, b, c = bank.unbind(0)
    d = (a >> 6) | ((b >> 4) & 12) | ((c >> 2) & 48)
    codes = torch.stack((a & 63, b & 63, c & 63, d), -1)
    return ((codes ^ 32).to(torch.int8) - 32).flatten(-2)


@torch.no_grad()
def encode(weight):
    if (
        weight.ndim != 2
        or not weight.numel()
        or weight.shape[1] % 64
        or weight.requires_grad
        or weight.dtype != torch.bfloat16
        or not torch.isfinite(weight).all()
    ):
        raise ValueError("Expected frozen finite BF16 matrix aligned to 64")
    n, k = weight.shape
    bank = weight.new_empty((3, n, k // 4), dtype=torch.uint8)
    steps = weight.new_empty((n, k // 64))
    for start in range(0, n, 128):
        r = slice(start, start + 128)
        y = weight[r].float().reshape(-1, k // 64, 64)
        radius = y.abs().amax(-1, keepdim=True) / 31
        best = None
        for ratio in RATIOS:
            scale = (radius * ratio).bfloat16().float()
            codes = (y / scale.clamp_min(torch.finfo(torch.float32).tiny)).round().clamp(-31, 31)
            loss = ((codes * scale).bfloat16().float() - y).square().sum(-1, keepdim=True)
            if best is None:
                saved, step, best = codes, scale, loss
            else:
                win = loss < best
                saved = torch.where(win, codes, saved)
                step = torch.where(win, scale, step)
                best = torch.minimum(best, loss)
        bank[:, r].copy_(_store(saved.reshape(-1, k).to(torch.int8)))
        steps[r].copy_(step.squeeze(-1))
    if not torch.isfinite(steps).all():
        raise ValueError("Nonfinite W6 scale")
    return bank, steps


def dimensions(bank, step):
    if (
        bank.ndim != 3
        or bank.shape[0] != 3
        or not bank.numel()
        or bank.dtype != torch.uint8
        or not bank.is_contiguous()
        or bank.shape[-1] % 16
        or step.device != bank.device
        or step.dtype != torch.bfloat16
        or not step.is_contiguous()
        or step.requires_grad
        or step.shape != (bank.shape[1], bank.shape[2] // 16)
    ):
        raise ValueError("Invalid W6 bank or group scales")
    return bank.shape[1], bank.shape[2] * 4


def materialize(bank, step):
    n, k = dimensions(bank, step)
    raw = unpack(bank).view(n, k // 64, 64)
    return (raw.float() * step.float()[:, :, None]).bfloat16().view(n, k)


class SixBitLinear(nn.Module):
    """Fixed shape for capture and direct package loading, with a portable CPU reference."""

    def __init__(self, bank, step, *, fused):
        super().__init__()
        n, k = dimensions(bank, step)
        if type(fused) is not bool or (
            fused and ((n, k) not in PLAN or not (bank.is_meta or bank.is_cuda))
        ):
            raise ValueError("Missing accelerator plan")
        self.in_features, self.out_features = k, n
        self.register_buffer("bank", bank)
        self.register_buffer("step", step)
        self.fused = fused
        self.plan = dict(zip(BATCHES, PLAN[n, k], strict=True)) if fused else {}
        if any(not permitted(b, n, k, 64, p) for b, p in self.plan.items()):
            raise ValueError("Unsupported W6 layout")
        self.eval()

    def effective(self):
        if self.fused:
            from occ_distill.models.full_w6_kernel import expand

            return expand(self.bank, self.step)
        return materialize(self.bank, self.step)

    def forward(self, hidden):
        if self.training or hidden.requires_grad:
            raise ValueError("W6 is inference only")
        if (
            self.fused
            and hidden.ndim == 3
            and hidden.shape[1] == 1
            and len(hidden) in self.plan
            and torch.is_inference_mode_enabled()
        ):
            from occ_distill.models.full_w6_kernel import decode

            return decode(hidden, self.bank, self.step, self.plan[len(hidden)])
        return F.linear(hidden, self.effective())

    @torch.inference_mode()
    def verify(self, generator):
        expected = materialize(self.bank, self.step)
        if not torch.equal(expected, self.effective()):
            raise ValueError("W6 expansion differs from reference")
        rows = []
        for b in BATCHES:
            x = torch.randn(
                b,
                1,
                self.in_features,
                device=expected.device,
                dtype=torch.bfloat16,
                generator=generator,
            )
            target = F.linear(x, expected).float()
            actual = self(x).float()
            error = float((actual - target).norm() / target.norm().clamp_min(1.0e-12))
            if not (0 <= error <= 0.003):
                raise ValueError(f"W6 decoder failed numerical agreement {error}")
            rows.append(dict(batch=b, relative=error, layout=self.plan.get(b, "reference")))
        return rows
