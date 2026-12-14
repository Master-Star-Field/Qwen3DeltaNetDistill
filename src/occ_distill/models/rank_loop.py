"""Train compact, depth-recurrent GDN cells without retaining dense teacher deltas.

The rank bound applies to each correction throughout optimization. The alternative
width design has no additive matrix correction. Its only GDN modulation is a
pair of per-depth diagonal scales. Train-time FP32 and deployment budgets are
separate. No simulator, codebook or reconstruction of a dense offset at runtime.
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models.loop_delta import (
    PROJECTIONS,
    DEFAULT_SCHEDULE,
    DepthGates,
    LoopDeltaDecoder,
)

DESIGNS = ("raw", "rms", "mean", "width")
TARGET = 2_772_477_952
# Text-only #60 incl. gates, shared embedding, untouched blocks and input_mix.
FIXED = 1_337_096_480
HIDDEN = 2560
FFN = 9216
DIMS = ((8192, HIDDEN), (4096, HIDDEN), (HIDDEN, 4096), (FFN, HIDDEN), (FFN, HIDDEN), (HIDDEN, FFN))


def storage(mode, rank=256, width=5632):
    if mode not in DESIGNS or not 1 <= rank <= HIDDEN or not 1 <= width <= FFN or width % 64:
        raise ValueError("Invalid recurrent design")
    if mode == "width":
        cores = 8 * (sum(i * j for i, j in DIMS[:3]) + 3 * 3 * HIDDEN * width)
        sides = 8 * 3 * sum(i + j for i, j in DIMS[:3])
    else:
        cores = 8 * sum(i * j for i, j in DIMS)
        sides = 8 * (3 if mode == "mean" else 2) * rank * sum(i + j for i, j in DIMS)
    return dict(
        cores=cores,
        sides=sides,
        fixed=FIXED,
        estimated_bytes=FIXED + cores + cores // 32 + 2 * sides,
    )


@torch.no_grad()
def balanced_factors(delta, energy, rank, seed):
    """Approximate left subspace of delta @ diag(RMS); keep right LS optimum.

    Q orthonormal implies B A = Q Q^T delta even for null calibration channels.
    Balancing the norms helps training two factors with a single Adam step size.
    """
    rows, cols = delta.shape
    if not 0 < rank <= min(rows, cols) or energy.shape != (cols,):
        raise ValueError("Rank or activation profile is incompatible")
    if not torch.isfinite(energy).all() or energy.min() < 0:
        raise ValueError("Bad activation second moments")
    gen = torch.Generator(device=delta.device).manual_seed(seed)
    d = delta.float()
    rms = energy.float().sqrt()
    scale = rms.clamp_min(0.02 * rms.mean().clamp_min(1e-8))
    wd = d * (scale / scale.mean())
    omega = torch.randn(cols, rank, device=d.device, generator=gen)
    q = torch.linalg.qr(wd @ omega, mode="reduced").Q
    for _ in range(2):
        v = torch.linalg.qr(wd.T @ q, mode="reduced").Q
        q = torch.linalg.qr(wd @ v, mode="reduced").Q
    right = (q.T @ d).contiguous()
    coef = right.norm(dim=1).clamp_min(1e-6).sqrt()
    return (q * coef).contiguous(), (right / coef[:, None]).contiguous()


class RankMap(nn.Module):
    """One FP32 master, two or three jointly optimized factor pairs."""

    def __init__(self, weights, energy, mode, rank, seed):
        super().__init__()
        if mode not in DESIGNS[:3] or len(weights) != 3 or len(energy) != 3:
            raise ValueError("Require three compatible visits")
        self.start = 0 if mode == "mean" else 1
        core = (
            sum(x.detach().float() for x in weights) / 3
            if not self.start
            else weights[0].detach().float().clone()
        )
        self.weight = nn.Parameter(core)
        self.left = nn.ParameterList()
        self.right = nn.ParameterList()
        for depth in range(self.start, 3):
            moment = energy[depth]
            if mode == "raw":
                moment = torch.ones_like(moment)
            b, a = balanced_factors(
                weights[depth].detach().float() - core.detach(), moment, rank, seed + depth
            )
            self.left.append(nn.Parameter(b))
            self.right.append(nn.Parameter(a))

    def forward(self, x, *, depth):
        if depth not in DEFAULT_SCHEDULE:
            raise ValueError("Unknown visit")
        y = F.linear(x, self.weight)
        i = depth - self.start
        if i >= 0:
            y = y + F.linear(F.linear(x, self.right[i]), self.left[i])
        return y


class ScaleMap(nn.Module):
    """Depth-dependent product diag(out) W diag(in); no offset."""

    def __init__(self, weights):
        super().__init__()
        rows, cols = weights[0].shape
        self.weight = nn.Parameter(sum(x.detach().float() for x in weights) / 3)
        self.ins = nn.Parameter(self.weight.new_ones((3, cols)))
        self.outs = nn.Parameter(self.weight.new_ones((3, rows)))

    def forward(self, x, *, depth):
        y = F.linear(x * self.ins[depth].to(x.dtype), self.weight)
        return y * self.outs[depth].to(y.dtype)


class SlimMap(nn.Module):
    """Step-routed channel banks. Indices are absorbed into the retained weights."""

    def __init__(self, weights, keep, axis):
        super().__init__()
        self.banks = nn.ParameterList(
            nn.Parameter(w.detach().index_select(axis, k).float())
            for w, k in zip(weights, keep, strict=True)
        )

    def forward(self, x, *, depth):
        return F.linear(x, self.banks[depth])


@torch.no_grad()
def keep_ffn(down, energy, width):
    if not 0 < width <= down.shape[1] or energy.shape != (down.shape[1],):
        raise ValueError("Bad channel selection")
    importance = down.float().square().sum(0) * energy
    return importance.topk(width).indices.sort().values


class CompactCell(LoopDeltaDecoder):
    def __init__(self, layers, moments, mode, rank, width, seed):
        # Do not allocate the legacy, dense depth offsets, even temporarily.
        nn.Module.__init__(self)
        if mode not in DESIGNS or len(layers) != 3:
            raise ValueError("Unknown architecture or layer group")
        attn = layers[0].linear_attn
        self.layer_idx = attn.layer_idx
        if any(m.linear_attn.layer_idx != self.layer_idx + i for i, m in enumerate(layers)):
            raise ValueError("Expected successive visits")
        self.geometry = {
            key: getattr(attn, key)
            for key in (
                "conv_dim",
                "conv_kernel_size",
                "key_dim",
                "value_dim",
                "num_k_heads",
                "head_k_dim",
                "num_v_heads",
                "head_v_dim",
            )
        }
        self.schedule = DEFAULT_SCHEDULE
        self.gates = nn.ModuleList(DepthGates(block) for block in layers)
        self.input_mix = nn.Parameter(torch.zeros(2, device=attn.in_proj_a.weight.device))
        self.projections = nn.ModuleDict()
        if mode == "width":
            keep = [
                keep_ffn(
                    layer.mlp.down_proj.weight, moments[self.layer_idx + i, "mlp.down_proj"], width
                )
                for i, layer in enumerate(layers)
            ]
        for idx, path in enumerate(PROJECTIONS):
            ws = [layer.get_submodule(path).weight for layer in layers]
            energy = [moments[self.layer_idx + i, path] for i in DEFAULT_SCHEDULE]
            if mode == "width":
                module = ScaleMap(ws) if idx < 3 else SlimMap(ws, keep, 1 if idx == 5 else 0)
            else:
                module = RankMap(ws, energy, mode, rank, seed + idx * 3)
            self.projections[path.split(".")[-1]] = module


def build(teacher, moments, mode, rank, width, seed):
    sizes = storage(mode, rank, width)
    if sizes["estimated_bytes"] > TARGET:
        raise ValueError("Deployment budget exceeded")
    cells = nn.ModuleList()
    for g in range(8):
        cell = CompactCell(
            teacher.layers[4 * g : 4 * g + 3], moments, mode, rank, width, seed + 100 * g
        )
        cells.append(nn.ModuleList([cell]))
    cores, sides = split_parameters(cells)
    actual = (sum(p.numel() for p in cores), sum(p.numel() for p in sides) - 16)
    if actual != (sizes["cores"], sizes["sides"]):
        raise ValueError(f"Budget mismatch: {actual} vs {sizes}")
    return cells


def split_parameters(cells):
    cores, sides = [], []
    for name, p in cells.named_parameters():
        if p.requires_grad:
            (cores if name.endswith(".weight") or ".banks." in name else sides).append(p)
    return cores, sides


class Moments:
    """Collect train-only moments from native teacher inputs and post-SwiGLU features."""

    def __init__(self, teacher):
        self.sums = {}
        self.handles = []
        self.teacher = teacher

    @torch.no_grad()
    def observe(self, key, module, args):
        x = args[0].detach()
        value = x.reshape(-1, x.shape[-1]).float().square().sum(0)
        if key in self.sums:
            self.sums[key].add_(value)
        else:
            self.sums[key] = value

    def __enter__(self):
        for i, layer in enumerate(self.teacher.layers):
            if i % 4 != 3:
                for path in PROJECTIONS:
                    self.handles.append(
                        layer.get_submodule(path).register_forward_pre_hook(
                            partial(self.observe, (i, path))
                        )
                    )
        return self.sums

    def __exit__(self, *args):
        for h in self.handles:
            h.remove()
        self.handles.clear()
