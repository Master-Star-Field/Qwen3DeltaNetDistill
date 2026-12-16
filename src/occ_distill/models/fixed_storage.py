"""Fixed representation for matched architecture comparisons only.

42 bytes per 64 weights: 32 low-nibble bytes, 8 bitplane bytes and 1 BF16
scale. This is not GGUF. The reference materializes BF16 for quality measurement;
serialized tensor size is not runtime GPU memory or an inference speed claim.
"""

import copy
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from occ_distill.models.loop_delta import PROJECTIONS
from occ_distill.models.shared_basis import Shell
from occ_distill.models.loop_core_int8 import RATIOS

REFERENCE = 2766600480
LIMIT = 2772477952
FIXED = 9787680


def pack_codes(codes):
    if codes.ndim != 2 or codes.shape[1] != 64 or codes.dtype != torch.int8:
        raise ValueError("Expected 64-code int8 blocks")
    unsigned = (codes.int() + 16).reshape(-1, 8, 8)
    lo = (unsigned[:, :, :4] & 15) | ((unsigned[:, :, 4:] & 15) << 4)
    high = ((unsigned >> 4) << torch.arange(8, device=codes.device)).sum(-1)
    return torch.cat((lo.reshape(-1, 32), high), dim=-1).to(torch.uint8)


def unpack_codes(words):
    if words.ndim != 2 or words.shape[1] != 40 or words.dtype != torch.uint8:
        raise ValueError("Expected 40-byte words")
    lo = words[:, :32].reshape(-1, 8, 4).int()
    top = (words[:, 32:, None].int() >> torch.arange(8, device=words.device)) & 1
    return ((torch.cat((lo & 15, lo >> 4), dim=2) | (top << 4)) - 16).reshape(-1, 64).to(torch.int8)


@torch.no_grad()
def encode(weight):
    if weight.ndim != 2 or weight.shape[1] % 64 or weight.dtype != torch.bfloat16:
        raise ValueError("Expected group-aligned BF16 matrix")
    y = weight.reshape(-1, 64).float()
    step = y.abs().amax(dim=1, keepdim=True) / 15
    best = code = scale = None
    for ratio in RATIOS:
        s = (step * ratio).bfloat16().float()
        values = (y / s.clamp_min(1e-30)).round().clamp(-15, 15)
        loss = ((s * values).bfloat16().float() - y).square().sum(dim=-1, keepdim=True)
        if best is None:
            code, scale, best = values, s, loss
        else:
            yes = loss < best
            code, scale, best = (
                torch.where(yes, a, b) for a, b in ((values, code), (s, scale), (loss, best))
            )
    words = pack_codes(code.to(torch.int8))
    return words, scale.bfloat16()


def decode(words, scale, cols):
    if (
        cols % 64
        or scale.dtype != torch.bfloat16
        or scale.shape != (words.shape[0], 1)
        or not words.numel()
    ):
        raise ValueError("Bad scale or matrix shape")
    return (unpack_codes(words).float() * scale.float()).bfloat16().reshape(-1, cols)


@torch.no_grad()
def convert(weight, store=None, key=None):
    if weight.ndim != 2 or not weight.numel() or weight.shape[1] % 64:
        raise ValueError("Only nonempty, 64-aligned matrices")
    cols = weight.shape[1]
    converted = torch.empty_like(weight, dtype=torch.bfloat16)
    pack = []
    for start in range(0, len(weight), 512):
        sl = slice(start, start + 512)
        words, scale = encode(weight[sl].bfloat16().contiguous())
        converted[sl].copy_(decode(words, scale, cols))
        if store is not None:
            pack.append((words.cpu(), scale.cpu()))
    if store is not None:
        if not key or key + ".q" in store:
            raise ValueError("Unsafe pack key")
        store[key + ".q"] = torch.cat([a for a, _ in pack])
        store[key + ".s"] = torch.cat([s for _, s in pack])
    return converted


class FrozenBank(nn.Module):
    def __init__(self, visits):
        super().__init__()
        for i, v in enumerate(visits):
            self.register_buffer("bank" + str(i), v)

    def forward(self, x, *, depth):
        return F.linear(x, self.effective(depth))

    def effective(self, depth):
        return getattr(self, "bank" + str(depth))


def expected_bytes(removed, parameters):
    if removed < 0 or removed >= 9216 or removed % 64 or parameters < 0:
        raise ValueError("Invalid architecture dimensions")
    return REFERENCE - 24 * 3 * 2560 * removed * 21 // 32 + 2 * parameters


def trim(w, key, indices):
    if indices is None or not key.startswith("mlp."):
        return w
    return w.index_select(1 if key == "mlp.down_proj" else 0, indices)


@torch.no_grad()
def backbone(teacher, groups, keep, *, store=None):
    """Retain the complete vocabulary, all ordinary attention and 24 GDN visits."""
    out = nn.ModuleList()
    layers = [None] * 32
    for g in range(8):
        src = groups[g][0]
        cell = Shell(teacher.layers[4 * g : 4 * g + 3])
        cell.gates = copy.deepcopy(src.gates)
        cell.input_mix = nn.Parameter(
            src.input_mix.bfloat16().detach().clone(), requires_grad=False
        )
        for path in PROJECTIONS:
            key = path.split(".")[-1]
            visits = []
            for d in range(3):
                w = src.projections[key].effective(d)
                indices = keep.get(4 * g + d)
                sliced = trim(w, path, indices)
                visits.append(convert(sliced, store, f"g{g}.p{d}.{key}"))
            cell.projections[key] = FrozenBank(visits)
        out.append(nn.ModuleList([cell]))
        block = copy.deepcopy(teacher.layers[4 * g + 3])
        for path, m in block.named_modules():
            if isinstance(m, nn.Linear):
                m.weight.copy_(convert(m.weight, store, f"layer{4 * g + 3}.{path}"))
        layers[4 * g + 3] = block
    vocab = convert(teacher.embed_tokens.weight, store, "vocab")
    student = SimpleNamespace(
        norm=teacher.norm,
        rotary_emb=teacher.rotary_emb,
        layers=layers,
        embed_tokens=nn.Embedding.from_pretrained(vocab, freeze=True),
    )
    out.eval().requires_grad_(False)
    if store is not None:
        for i, blocks in enumerate(out):
            for k, v in blocks[0].state_dict().items():
                if not k.startswith("projections."):
                    store[f"g{i}.{k}"] = v.cpu().contiguous().clone()
            for k, v in layers[i * 4 + 3].state_dict().items():
                if v.ndim != 2:
                    store[f"layer{i * 4 + 3}.{k}"] = v.cpu().contiguous().clone()
        store["norm.weight"] = student.norm.weight.detach().cpu().contiguous().clone()
        for k, b in student.rotary_emb.named_buffers():
            store["rotary." + k] = b.detach().cpu().contiguous().clone()
    return student, out


def payload(store):
    return sum(t.numel() * t.element_size() for t in store.values())


def logit_loss(
    pred,
    ref,
    labels,
    student_head,
    teacher_head,
    *,
    backward=False,
    smoothing=1.0,
    denominator=None,
    gradient_scale=1.0,
):
    """Distinguish two tied vocabularies, scoring the untouched teacher with its own."""
    total = labels.numel()
    denominator = denominator or total
    if denominator < total or smoothing <= 0 or denominator < 1:
        raise ValueError("Invalid KL normalization")
    grad = torch.zeros_like(pred) if backward else None
    acc = pred.new_zeros(2, dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, total, 64):
            cut = slice(start, min(total, start + 64))
            t = F.linear(ref[0, cut], teacher_head).float()
            s = F.linear(pred[0, cut], student_head).float()
            logp = F.log_softmax(t / smoothing, dim=-1)
            logq = F.log_softmax(s / smoothing, dim=-1)
            p = logp.exp()
            acc[0].add_((p * (logp - logq)).sum() * smoothing**2)
            acc[1].add_(F.cross_entropy(s, labels[0, cut], reduction="sum"))
            if backward:
                dy = (logq.exp() - p) * (smoothing * gradient_scale / denominator)
                grad[0, cut] = dy.to(student_head.dtype) @ student_head
    return acc / denominator, grad
