"""Independent, evaluation-only controls for the shared recurrent layer."""

from collections import Counter

import torch

from occ_distill.models.loop_delta import ARCHITECTURE, LoopDeltaDecoder, make_groups

_ATTENTION = frozenset(("in_proj_qkv", "in_proj_z", "out_proj"))
_FFN = frozenset(("gate_proj", "up_proj", "down_proj"))
_MASKS = {"tie_gdn": _ATTENTION, "tie_ffn": _FFN, "tie_both": _ATTENTION | _FFN}


def validate_controls(cfg):
    """Match interventions to the trained Loop checkpoint, never the dev or test labels."""
    controls = cfg.get("controls", {})
    models = cfg["models"]
    allowed = {*_MASKS, "initialize"}
    if (
        not isinstance(controls, dict)
        or not set(controls).issubset(models)
        or not set(controls.values()).issubset(allowed)
        or len(controls) != len(set(controls.values()))
        or {"OCC", "Loop", cfg.get("time_decode")}.intersection(controls)
        or any(not models.get("Loop") or models[k] != models["Loop"] for k in controls)
    ):
        raise ValueError("Invalid Loop control plan")
    return controls


def _validate(selection):
    if selection.get("architecture") != ARCHITECTURE:
        raise ValueError("These controls require the full recurrent Loop")
    active = selection["active_groups"]
    if active != sorted(set(active)) or not active or any(g not in range(8) for g in active):
        raise ValueError("Invalid controlled group IDs")
    if any(selection["schedules"].get(str(g)) != [0, 1, 2] for g in active):
        raise ValueError("Control requires a common three-iteration schedule")
    return active


@torch.no_grad()
def apply_intervention(model, selection, treatment):
    """Only alter private in-memory weights. A fresh engine is used for each control."""
    active = _validate(selection)
    if treatment == "initialize":
        if len(model.layers) != 32 or any(isinstance(b, LoopDeltaDecoder) for b in model.layers):
            raise ValueError("Initialization starts from all original OCC layers")
        groups = make_groups(model, selection, initialize=True)
        groups.to(dtype=torch.bfloat16).eval().requires_grad_(False)
        layers = []
        for g, group in enumerate(groups):
            layers.extend(group if group else model.layers[4 * g : 4 * g + 3])
            layers.append(model.layers[4 * g + 3])
        model.layers = torch.nn.ModuleList(layers)
    elif treatment not in _MASKS:
        raise ValueError("Unknown offset control")
    recurrent = [layer for layer in model.layers if isinstance(layer, LoopDeltaDecoder)]
    if [block.layer_idx for block in recurrent] != [4 * g for g in active]:
        raise ValueError("Replacement layout changed")
    for block in recurrent:
        if set(block.projections) != _ATTENTION | _FFN or tuple(block.schedule) != (0, 1, 2):
            raise ValueError("Control needs all original projections and passes")
        if any(p.requires_grad for p in block.parameters()):
            raise ValueError("Controls require frozen weights")
    tied = _MASKS.get(treatment, set())
    counts = Counter()
    for block in recurrent:
        for name, projection in block.projections.items():
            counts["projections"] += 1
            if name in tied:
                counts["masked_projections"] += 1
                counts["masked_elements"] += projection.codes.numel()
                projection.codes.zero_()
    return dict(treatment=treatment, **counts)
