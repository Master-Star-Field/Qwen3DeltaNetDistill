"""Independent final panel with one preselected eight-group physical deployment."""

from occ_distill.evaluation.frozen_student import (
    digest,
    source_profile,
    validate_parent,
    selected_runtime,
)

NAMES = ("OCC", "Loop", "Packed")
B_SHA = "5255cfbcc48ef36c941c0a33286bcbb1506604fbd0dcd80a1df364051bb38d6d"
FORMAT = "4ec4c5e5a49c9a64adb5f4b24b84c48214b18dd5ab2f4dbee2da4a12deb2a460"
SOURCE = "3038795a7459285e3ed4292e175a28abeaff622cd80adc1311f039013a78045c"


def validate(cfg):
    validate_parent(cfg)
    plan = cfg["unseen"]
    decision = cfg["selection"]
    if (
        list(cfg["models"]) != ["OCC", "Loop"]
        or cfg["controls"] != {}
        or set(decision) != {"sha256", "candidate", "cache"}
        or not digest(decision["sha256"])
        or type(decision["candidate"]) is not int
        or decision["cache"] not in ("native", "grouped", "prefix", "prefix_arena", "batched")
        or not selected_runtime(cfg["frozen"], decision)
        or any(
            k in cfg
            for k in (
                "vocabulary",
                "calibration",
                "compression",
                "exam",
                "decode_plan",
                "placement",
            )
        )
        or plan["arm"] != "B"
        or plan["batch"] != 16
        or plan["file_sha256"] != B_SHA
        or plan["views"] != 512
        or plan["unique"] != 256
        or plan["tokens"] != 59924
        or plan["source_sha256"] != SOURCE
        or plan["layout_sha256"] != FORMAT
        or plan["labels"] != [32, 33, 34, 35, 36]
    ):
        raise ValueError("Invalid unseen B design")


def preflight(cfg, series):
    validate(cfg)
    source_profile(cfg, series)


def packed_engine(cfg, root, folder):
    from occ_distill.evaluation.engine import Engine

    if cfg["selection"]["cache"] in ("prefix", "prefix_arena"):
        from occ_distill.evaluation.prefix_engine import PrefixEngine

        return PrefixEngine(
            root,
            checkpoint=folder,
            backend="fused",
            fixed_workspace=cfg["selection"]["cache"] == "prefix_arena",
        )
    extra = (
        {"cache_quantum": 128, "prefill_layout": "grouped"}
        if cfg["selection"]["cache"] == "grouped"
        else {}
    )
    if cfg["selection"]["cache"] == "batched":
        extra = {"cache_quantum": 2048, "prefill_layout": "batched"}
    return Engine(root, group="Full", checkpoint=folder, **extra)
