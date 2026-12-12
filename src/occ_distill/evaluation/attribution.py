"""Separate parameter updates from ordinary weight coding on unchanged OCC.

This is an explanatory comparison only. The six paths never choose a model
or an encoding from their scores. Three of the six also run fixed timings.
"""

import json
import math
import hashlib
from collections import Counter

import torch

from occ_distill.evaluation import frozen_student
from occ_distill.runtime.paths import ROOT
from occ_distill.models.loop_delta import PROJECTIONS, LoopDeltaDecoder
from occ_distill.models.plain_int8 import PlainProjection, encode_three
from occ_distill.models.loop_compiled import materialize
from occ_distill.evaluation.loader_probe import memory, tensor_hash
from occ_distill.evaluation.loop_controls import apply_intervention
from occ_distill.evaluation.fixed_partition import SHAPES
from occ_distill.evaluation.paired_reasoning import read, identities
from occ_distill.evaluation.core_intervention import COORDINATES, offset_digest
from occ_distill.evaluation.compiled_intervention import verify_layout, compile_export

PIN = "9e4266843a97a1bbaba4d26063126b7b641090c2e41ee6f52989617dfc9f9be7"
SELECTION = "d21040ea309c4a99fc44ee2bb632eab4d391192dd2ff83c2d3a4e8bc415e8e32"
LABELS = ["OCC", "Direct", "Common", "Init", "Loop", "Packed"]
MEASURE = ["OCC", "Direct", "Packed"]
COMPRESS = {"Packed": "attribution_w8"}
SIZES = dict(
    OCC=8411502848,
    Direct=5790718208,
    Common=5734357248,
    Init=5734357280,
    Loop=6664313120,
    Packed=5734357280,
)
BATCHES = (1, 8, 32)


def design():
    return dict(
        control="ordinary_OCC",
        timing=MEASURE.copy(),
        order=LABELS.copy(),
        cache="native",
        bits=8,
        scale="bf16",
        columns=64,
        visits=3,
        original_matrices=144,
        learned_steps=256,
        source=29,
    )


def validate(cfg):
    frozen_student.validate_parent(cfg)
    parent = cfg["models"]["Loop"]
    digest = hashlib.sha256(
        json.dumps(cfg["frozen"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if (
        cfg.get("attribution") != design()
        or digest != PIN
        or cfg["compression"] != COMPRESS
        or list(cfg["models"]) != LABELS
        or cfg["models"]
        != dict(OCC=None, Direct=None, Common=None, Init=parent, Loop=parent, Packed=parent)
        or parent["channel-selection.json"] != SELECTION
        or cfg["controls"] != {}
        or len(cfg["inputs"]) != 2
        or not all(
            frozen_student.digest(v) and k == "loop-guarded-" + v[:12]
            for k, v in cfg["inputs"].items()
        )
        or any(
            k in cfg
            for k in (
                "calibration",
                "vocabulary",
                "placement",
                "exam",
                "decode_plan",
                "prefix_study",
                "selection",
                "unseen",
                "runtime",
            )
        )
    ):
        raise ValueError("Invalid six-way attribution design")
    return {}


def paths(cfg, series):
    validate(cfg)
    frozen_student.source_profile(cfg, series)
    parent = identities(dict(cfg, models={"OCC": None, "Loop": cfg["models"]["Loop"]}), series)[
        "Loop"
    ]
    return dict(OCC=None, Direct=None, Common=None, Init=parent, Loop=parent, Packed=parent)


def engine(cfg, label, root, folder):
    from occ_distill.evaluation.engine import Engine

    validate(cfg)
    if label not in LABELS or (folder is None) != (label in ("OCC", "Direct", "Common")):
        raise ValueError("Wrong attribution arm")
    if label in ("Loop", "Packed"):
        return Engine(root, group="Full", checkpoint=folder)
    # Init uses only the validated channel selection, and starts from the teacher.
    return Engine(root)


def _check_map(p, rng):
    w = materialize(p.bank, p.step)
    if not torch.equal(w, p.effective()):
        raise ValueError("Incorrect expansion of a direct matrix")
    worst = 0.0
    for b in BATCHES:
        x = torch.randn(b, 1, p.in_features, device=w.device, dtype=w.dtype, generator=rng)
        ref = torch.nn.functional.linear(x.float(), w.float()).bfloat16().float()
        rel = float((p(x).float() - ref).norm() / ref.norm().clamp_min(1.0e-8))
        if not math.isfinite(rel) or rel > 0.003:
            raise ValueError("Decoder changed a control projection")
        worst = max(worst, rel)
    return worst


@torch.inference_mode()
def quantize_teacher(model, layout, *, common):
    if (
        model.training
        or any(p.requires_grad for p in model.parameters())
        or len(model.layers) != 32
    ):
        raise ValueError("Must encode a fresh teacher")
    if memory(model) != SIZES["OCC"]:
        raise ValueError("Incorrect teacher storage")
    plan = verify_layout(layout, SHAPES)
    tensors = []
    errors = []
    shapes = Counter()
    rng = torch.Generator(device="cuda").manual_seed(920053)
    for start in range(0, 32, 4):
        blocks = model.layers[start : start + 3]
        if model.layers[start + 3].block_type != "full_attention" or any(
            x.block_type != "linear_attention" or x.linear_attn.layer_idx != start + j
            for j, x in enumerate(blocks)
        ):
            raise ValueError("Not an original GDN triplet")
        for path in PROJECTIONS:
            parent, name = path.split(".")
            maps = [x.get_submodule(path) for x in blocks]
            if any(not isinstance(p, torch.nn.Linear) or p.bias is not None for p in maps):
                raise ValueError("Expected a dense projection without bias")
            weights = [x.weight for x in maps]
            n, k = weights[0].shape
            shapes[(n, k)] += 1
            by_batch = {b: plan[b, n, k, 64] for b in BATCHES}
            banks, steps = encode_three(weights, common=common)
            for j, block in enumerate(blocks):
                p = PlainProjection(banks[j], steps[0 if common else j], plan=by_batch)
                errors.append(_check_map(p, rng))
                setattr(getattr(block, parent), name, p)
            tensors.extend([(f"{start}.{path}.codes", banks), (f"{start}.{path}.steps", steps)])
    if (
        set(shapes) != SHAPES
        or sum(shapes.values()) != 48
        or sum(x * y * z for (x, y), z in shapes.items()) != 2 * COORDINATES
        or len(errors) != 144
        or any(isinstance(b, LoopDeltaDecoder) for b in model.layers)
    ):
        raise ValueError("Control coverage changed")
    return dict(
        matrices=len(errors),
        checks=len(errors) * len(BATCHES),
        max_error=max(errors),
        sha256=tensor_hash(tensors),
        common=common,
    )


@torch.inference_mode()
def apply(model, cfg, label, previous=None):
    validate(cfg)
    if label not in LABELS:
        raise ValueError("Unknown compression arm")
    frozen = cfg["frozen"]["receipt"]
    layout = frozen["layout"]
    info = None
    if label in ("Direct", "Common"):
        info = quantize_teacher(model, layout, common=label == "Common")
    elif label == "Init":
        sel = ROOT.parent / frozen_student.SOURCE / "channel-selection.json"
        frozen_student.verified(sel, SELECTION)
        proof = apply_intervention(model, read(sel), "initialize")
        if proof != {"treatment": "initialize", "projections": 48}:
            raise ValueError("Unexpected initial projections")
        if any(
            torch.count_nonzero(m.input_mix)
            for m in model.layers
            if isinstance(m, LoopDeltaDecoder)
        ):
            raise ValueError("Initialized model changed input mixing")
        info = frozen_student.signature(compile_export(model, active=list(range(8)), layout=layout))
        if (
            info["core_sha256"] == frozen["core_sha256"]
            or info["offsets_sha256"] != frozen["offsets_sha256"]
        ):
            raise ValueError("Untrained effect cannot be isolated")
    elif label == "Packed":
        info = frozen_student.replay(model, cfg)
    elif label == "Loop":
        if offset_digest(model) != frozen["offsets_sha256"]:
            raise ValueError("Different frozen offsets")
        info = dict(offsets_sha256=frozen["offsets_sha256"])
    n = memory(model)
    if n != SIZES[label]:
        raise ValueError(f"Unexpected {label} storage: {n} bytes")
    result = dict(treatment="w8_" + label, after=n, receipt=info)
    if previous is not None:
        # A second computation validates each projection. Only the numerical
        # test's last floating digits may differ between CUDA reductions.
        def identity(record):
            item = dict(record)
            if label in ("Direct", "Common"):
                item["receipt"] = dict(item["receipt"])
                err = item["receipt"].pop("max_error")
                if not 0 <= err <= 0.003:
                    raise ValueError("Control numerical check failed")
            return item

        if identity(previous) != identity(result):
            raise ValueError("Model changed between comparisons")
    return result
