"""Audit an optional INT8 representation of the shared, trained projection bases.

All labels and metric targets are outside this module. Each pack is rebuilt
from the same BF16 parent and must yield the same digest in both suites.
"""

import gc
import math
from collections import Counter

import torch

from occ_distill.models.loop_delta import LoopLinear, LoopDeltaDecoder
from occ_distill.models.loop_core_int8 import PackedCore, compress, decode_core
from occ_distill.evaluation.loader_probe import memory, tensor_hash

COORDINATES = 450887680
SAVED = COORDINATES * (64 - 2) // 64
LAYER_IDS = [12, 16, 24, 28]


def bases(model):
    return [
        (f"{block.layer_idx}.{name}", p)
        for block in model.modules()
        if isinstance(block, LoopDeltaDecoder)
        for name, p in block.projections.items()
    ]


def offset_digest(model):
    return tensor_hash(
        (name + "." + k, getattr(p, k)) for name, p in bases(model) for k in ("codes", "scales")
    )


def pack_digest(model):
    return tensor_hash(
        (name + "." + k, getattr(p, k)) for name, p in bases(model) for k in ("core", "step")
    )


def stats(old, new):
    loss = []
    for depth in (0, 1, 2):
        fused = new.effective(depth)
        reference = decode_core(new.core, new.step, new.codes, new.scales, new.group_size, depth)
        if not torch.equal(fused, reference):
            raise ValueError(f"Triton projection mismatch at depth {depth}")
        target = old.effective(depth).float()
        diff = fused.float() - target
        e = diff.square().sum().item()
        w = target.square().sum().item()
        if not math.isfinite(w + e) or w <= 0:
            raise ValueError("Invalid reference")
        loss.append([e, w])
    return loss


@torch.no_grad()
def repack(model, *, details):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Need a frozen inference model")
    layers = [b for b in model.modules() if isinstance(b, LoopDeltaDecoder)]
    if [m.layer_idx for m in layers] != LAYER_IDS or any(b.schedule != (0, 1, 2) for b in layers):
        raise ValueError("Unexpected trained groups")
    if len(bases(model)) != 24 or any(
        not isinstance(p, LoopLinear) or p.group_size != 64 for _, p in bases(model)
    ):
        raise ValueError("Unexpected projection set")
    before = memory(model)
    original = offset_digest(model)
    rows = []
    if details:
        for layer in layers:
            for name, p in list(layer.projections.items()):
                joint = PackedCore(p, joint=True, fused=True)
                direct = PackedCore(p, joint=False, fused=True)
                repro = stats(p, joint)
                naive = stats(p, direct)
                if sum(x[0] for x in repro) > sum(x[0] for x in naive) * 1.00001 or any(
                    v[1] != u[1] for v, u in zip(repro, naive, strict=True)
                ):
                    raise ValueError("Calibration did not preserve the all-visit error bound")
                if not torch.equal(p.codes, joint.codes) or not torch.equal(p.scales, joint.scales):
                    raise ValueError("Phase-specific parameters changed")
                n = p.weight.numel()
                rows.append(
                    dict(
                        layer=layer.layer_idx,
                        name=name,
                        coordinates=n,
                        saved=n - joint.step.numel() * 2,
                        joint=repro,
                        naive=naive,
                    )
                )
                layer.projections[name] = joint
                del direct, joint
        del p
    else:
        rows = compress(model, joint=True, fused=True)
    gc.collect()
    torch.cuda.synchronize()
    after = memory(model)
    if (
        before - after != SAVED
        or sum(r["saved"] for r in rows) != SAVED
        or sum(r["coordinates"] for r in rows) != COORDINATES
        or Counter(r["layer"] for r in rows) != {i: 6 for i in LAYER_IDS}
        or offset_digest(model) != original
    ):
        raise ValueError("Unexpected packed storage, layer or offsets")
    return dict(
        treatment="int8_shared",
        before=before,
        after=after,
        saved=before - after,
        offsets_sha256=original,
        core_sha256=pack_digest(model),
        rows=rows,
    )
