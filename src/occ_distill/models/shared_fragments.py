"""Share short learned basis fragments across all 24 recurrent FFN maps."""

import torch
import torch.nn.functional as F
from torch import nn


@torch.no_grad()
def closest(samples, bank, k):
    """Signed cosine neighbors followed by a row-wise ridge fit."""
    if (
        samples.ndim != 2
        or bank.ndim != 2
        or samples.shape[-1] != bank.shape[-1]
        or not 1 <= k <= len(bank)
    ):
        raise ValueError("Bad bank dimensions")
    atoms = F.normalize(bank.float(), dim=-1)
    indices = []
    weights = []
    regularizer = torch.eye(k, device=bank.device)[None] * 1e-4
    for part in samples.float().split(2048):
        sim = part @ atoms.T
        idx = sim.abs().topk(k, dim=-1).indices
        rows = atoms[idx]
        gram = rows @ rows.transpose(1, 2)
        b = sim.gather(1, idx)
        coef = torch.linalg.solve(gram + regularizer, b.unsqueeze(-1)).squeeze(-1)
        indices.append(idx)
        weights.append(coef)
    return torch.cat(indices), torch.cat(weights)


@torch.no_grad()
def spherical(samples, centers, seed, steps):
    if not 1 <= centers <= len(samples) or samples.ndim != 2:
        raise ValueError("Bad number of atoms")
    gen = torch.Generator(device=samples.device).manual_seed(seed)
    y = F.normalize(samples.float(), dim=-1)
    ids = torch.randperm(len(y), device=y.device, generator=gen)[:centers]
    bank = y[ids].contiguous()
    for _ in range(steps):
        tally = torch.zeros_like(bank)
        for part in y.split(2048):
            dot = part @ bank.T
            idx = dot.abs().argmax(-1, keepdim=True)
            signed = part * dot.gather(1, idx).sign()
            tally.index_add_(0, idx.flatten(), signed)
        bank = torch.where(tally.norm(dim=1, keepdim=True) > 1e-8, F.normalize(tally, dim=-1), bank)
    return bank


class Codebook(nn.Module):
    """Fixed indices. Atoms and signed coefficients may be optimized jointly."""

    def __init__(self, blocks, length, centers, k, seed, steps, random=False):
        super().__init__()
        if not blocks or not 1 <= k <= centers <= 32767 or steps < 0:
            raise ValueError("Invalid fragment design")
        dim, r = blocks[0].shape
        if dim % length or any(b.shape != (dim, r) for b in blocks):
            raise ValueError("Incompatible factor shape")
        self.dim, self.r, self.length = dim, r, length
        flat = torch.stack([b.detach().T for b in blocks]).contiguous().view(-1, length).float()
        if random:
            rng = torch.Generator(device=flat.device).manual_seed(seed)
            centers_tensor = F.normalize(
                torch.randn(centers, length, device=flat.device, generator=rng), dim=-1
            )
        else:
            centers_tensor = spherical(flat, centers, seed, steps)
        idx, weights = closest(flat, centers_tensor, k)
        self.register_buffer("indices", idx.view(len(blocks), -1, k).short())
        self.bank = nn.Parameter(centers_tensor.bfloat16(), requires_grad=False)
        self.factors = nn.Parameter(
            weights.view(len(blocks), -1, k).bfloat16(), requires_grad=False
        )

    def decode(self, index):
        rows = self.bank[self.indices[index].long()]
        coef = self.factors[index].unsqueeze(-1)
        return (rows * coef).sum(-2).reshape(self.r, self.dim).T.contiguous()

    def bytes(self):
        return sum(t.numel() * t.element_size() for t in self.state_dict().values())


@torch.no_grad()
def compile_bank(private, slots, length, centers, k, seed, steps, random=False):
    from occ_distill.models.shared_ffn import param
    from occ_distill.models.shared_basis import Factors

    # The unbalanced LS solution has very different left/right norms. Normalize
    # directions in spherical(), retain amplitudes in the per-fragment mixture.
    blocks = [p for j in slots for p in (private[str(j)].u, private[str(j)].v)]
    pack = Codebook(blocks, length, centers, k, seed, steps, random=random)
    mats = nn.ModuleDict()
    errors = []
    for i, j in enumerate(slots):
        u = pack.decode(2 * i)
        v = pack.decode(2 * i + 1)
        f = Factors(param(u), param(v))
        mats[str(j)] = f
        exact = private[str(j)].dense().float()
        errors.append(
            float((exact - f.dense().float()).square().sum() / exact.square().sum().clamp_min(1e-8))
        )
    return pack, mats, errors
