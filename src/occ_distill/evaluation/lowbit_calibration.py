"""Collect paired second moments for all visits, from sealed training episodes only."""

import json
import hashlib
import argparse
from pathlib import Path
from collections import Counter

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.paths import ROOT
from occ_distill.runtime.events import emit
from occ_distill.models.loop_delta import LoopLinear
from occ_distill.evaluation.paired_reasoning import read, identities
from occ_distill.evaluation.core_intervention import bases

FILE = ROOT / "runs/activation-stats.json"
MANIFEST = "8435b72825de37fbca5bc07275fce30662518c6d4a12550d4f2fed052713a687"
SPEC = dict(
    manifest=MANIFEST,
    split="train",
    begin=[0, 64],
    episodes=64,
    limit=256,
    tokens=[15724, 14697],
    common_bits=1,
    unique_prefixes=221,
    ids_sha256=[
        "a98a981358a81c5e3bb450a2d04bd10c25a7566634ec182fa13f866f5a2ff8c1",
        "ec0ee76324fc2b500dcbe228a87e096b92cbc18bc1582adf690be36d973c6409",
    ],
)


def split_prompts(folder):
    rows = [
        json.loads(v) for v in (folder / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if len(rows) != 256 or len({r["record_id"] for r in rows}) != 256:
        raise ValueError("Wrong calibration population")
    prefixes = list(dict.fromkeys(tuple(r["ids"][: SPEC["limit"]]) for r in rows))
    if len(prefixes) != SPEC["unique_prefixes"]:
        raise ValueError("Wrong number of unique prefixes")
    parts = []
    for start, count in zip(SPEC["begin"], SPEC["tokens"], strict=True):
        prompts = [list(p) for p in prefixes[start : start + SPEC["episodes"]]]
        if (
            not all(prompts)
            or sum(map(len, prompts)) != count
            or signature(prompts) != SPEC["ids_sha256"][len(parts)]
        ):
            raise ValueError("Wrong calibration size")
        parts.append(prompts)
    return parts


def signature(prompts):
    return hashlib.sha256(json.dumps(prompts, separators=(",", ":")).encode()).hexdigest()


@torch.inference_mode()
def collect(engine, prompts, layers):
    """No batching/padding, no samples from autoregressive generations."""
    if not layers or len(dict(layers)) != len(layers):
        raise ValueError("Empty or duplicated layer list")
    sums = {}
    counts = Counter()

    def observer(name):
        def receive(mod, args, kwargs):
            depth = kwargs["depth"]
            hidden = args[0]
            if (
                type(depth) is not int
                or depth not in (0, 1, 2)
                or hidden.shape[-1] != mod.weight.shape[-1]
                or hidden.ndim not in (2, 3)
            ):
                raise ValueError("Incorrect visit")
            features = hidden.reshape(-1, hidden.shape[-1]).float()
            sums[name][depth].add_(features.square().sum(0, dtype=torch.float64))
            counts[name, depth] += features.shape[0]

        return receive

    hooks = []
    try:
        for name, layer in layers:
            if not isinstance(layer, LoopLinear) or layer.training:
                raise ValueError("Expected frozen loop layers")
            sums[name] = layer.weight.new_zeros((3, layer.weight.shape[1]), dtype=torch.float64)
            hooks.append(layer.register_forward_pre_hook(observer(name), with_kwargs=True))
        for prompt in prompts:
            engine.prefill([prompt], max_new=1, pad_id=0)
    finally:
        for hook in hooks:
            hook.remove()
        engine.release_batch()
    count = sum(map(len, prompts))
    if count == 0 or counts != Counter({(name, d): count for name in sums for d in range(3)}):
        raise ValueError("Missing or repeated visit")
    output = {}
    for name, value in sums.items():
        moments = (value / count).float()
        if not torch.isfinite(moments).all() or not (moments.sum(1) > 0).all():
            raise ValueError("Invalid activation moment")
        output[name] = moments.cpu().tolist()
    return dict(tokens=count, episodes=len(prompts), ids_sha256=signature(prompts), moments=output)


def run(cfg):
    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files
    from occ_distill.evaluation.transfer_suite import validate, verify_lineage, protected_inputs

    validate(cfg)
    design = SPEC
    if cfg.get("compression") == {"Packed": "shared_866"}:
        from occ_distill.evaluation.shared_export import DESIGN

        design = DESIGN
    if cfg.get("calibration") != design or FILE.exists():
        raise ValueError("Require a fresh calibration")
    parents = identities(cfg, ROOT.parent)
    verify_lineage(cfg, parents)
    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, cfg)
    verify_evaluation_files(cfg)
    protected_inputs(cfg, model)
    parts = split_prompts(ROOT.parent / ("loop-guarded-" + MANIFEST[:12]))
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    engine = Engine(ROOT, group="Full", checkpoint=parents["Loop"])
    records = []
    try:
        for i, prompts in enumerate(parts):
            record = collect(engine, prompts, bases(engine.model))
            emit(
                "activation_profile",
                step=i + 1,
                tokens=record["tokens"],
                projections=len(record["moments"]),
            )
            records.append(record)
    finally:
        engine.close()
    atomic_json(
        FILE, dict(design=design, parent=cfg["models"]["Loop"]["training.pt"], records=records)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    cfg = read(parser.parse_args().profile)
    tracking.start("activation-profile")
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
