"""Verify the frozen 8/6/6 codes before isolating decode scheduling on the same weights."""

import torch

from occ_distill.evaluation import frozen_student
from occ_distill.models.loop_delta import LoopDeltaDecoder
from occ_distill.evaluation.loader_probe import memory, tensor_hash
from occ_distill.models.shared_partition import PartitionedShared
from occ_distill.evaluation.fixed_partition import DIGEST, validate_plan
from occ_distill.evaluation.paired_reasoning import identities
from occ_distill.evaluation.core_intervention import bases

LABELS = ["OCC", "Loop", "Packed"]
COMPRESS = {"Packed": "shared_split"}
DESIGN = {
    "source": 45,
    "layout": DIGEST,
    "tolerance": 0.003,
    "visits": 3,
    "projections": 48,
    "batches": [1, 8, 32],
}
WEIGHTS = 8411502848


def validate(cfg):
    frozen_student.validate_parent(cfg)
    validate_plan(cfg["decode_plan"])
    if (
        cfg["frozen"]["origin"] not in (45, 51)
        or cfg.get("acceleration") != dict(DESIGN, source=cfg["frozen"]["origin"])
        or cfg.get("compression") != COMPRESS
        or list(cfg["models"]) != LABELS
        or cfg["models"]["OCC"] is not None
        or cfg["models"]["Loop"] != cfg["models"]["Packed"]
        or cfg["controls"] != {}
        or not frozen_student.digest(cfg["models"]["Loop"]["channel-selection.json"])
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
                "runtime",
                "attribution",
                "placement",
                "selection",
                "prefix_study",
                "exam",
                "unseen",
            )
        )
    ):
        raise ValueError("Unpinned shared split trial")
    return {}


def paths(cfg, series):
    validate(cfg)
    frozen_student.source_profile(cfg, series)
    return identities(cfg, series)


def digest(model):
    return tensor_hash(
        (f"{name}.{tag}", getattr(p, tag))
        for name, p in bases(model)
        for tag in ("anchor", "delta", "steps")
    )


@torch.inference_mode()
def install(model, plan, *, verify):
    blocks = [b for b in model.modules() if type(b) is LoopDeltaDecoder]
    if (
        model.training
        or [b.layer_idx for b in blocks] != list(range(0, 32, 4))
        or len(bases(model)) != 48
    ):
        raise ValueError("Invalid shared loop parent")
    generator = torch.Generator(device="cuda").manual_seed(60606)
    rows = []
    for block in blocks:
        if tuple(block.schedule) != (0, 1, 2) or len(block.projections) != 6:
            raise ValueError("Missing or repeated pass")
        for key, p in list(block.projections.items()):
            q = PartitionedShared(p, plan)
            block.projections[key] = q
            if verify:
                rows.append(
                    dict(
                        name=f"{block.layer_idx}.{key}",
                        shape=list(p.anchor.shape),
                        checks=q.verify(generator),
                    )
                )
    return rows


def apply(model, cfg, label, previous=None):
    if label not in LABELS:
        raise ValueError("Unexpected arm")
    receipt = None if label == "OCC" else frozen_student.replay(model, cfg)
    after = WEIGHTS if receipt is None else receipt["after"]
    result = dict(treatment="shared_split", receipt=receipt, after=after, layout=None, checks=[])
    if label == "Packed":
        plan = validate_plan(cfg["decode_plan"])
        result["layout"] = DIGEST
        result["checks"] = install(model, plan, verify=previous is None)
        field = "baseline" if cfg["frozen"]["origin"] == 51 else "core_sha256"
        if digest(model) != receipt[field]:
            raise ValueError("Shared code storage changed during schedule switch")
    if memory(model) != after:
        raise ValueError("Weight footprint changed")
    if previous is not None:
        if dict(previous, checks=[]) != result or len(previous["checks"]) != (
            48 if label == "Packed" else 0
        ):
            raise ValueError("Shared schedule replay failed")
        return previous
    return result
