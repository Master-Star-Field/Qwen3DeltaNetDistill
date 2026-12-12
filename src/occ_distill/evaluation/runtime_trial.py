"""Factorial inference audit. Match both weights and attention backends.

   OCC       original weights, original cache
   Loop      pinned eight-group student, original cache
   Tuned     original weights, updated cache
   Packed    pinned eight-group student, updated cache

This allows savings from a smaller cache to be attributed separately from
the difference between weights on a common inference backend. The W6 control
instead leaves all caches unchanged and applies an identical W6 encoding to the
full-attention layers in Tuned and Packed.
"""

from occ_distill.evaluation import frozen_student
from occ_distill.evaluation.loader_probe import memory
from occ_distill.evaluation.paired_reasoning import identities

LABELS = ["OCC", "Loop", "Tuned", "Packed"]
WEIGHTS = 8411502848
COMPRESS = {"Packed": "frozen_runtime"}


def design(cache):
    if cache not in ("prefix", "prefix_arena", "grouped", "batched"):
        raise ValueError("Unsupported memory layout")
    return dict(
        cache=cache,
        quantum=2048 if cache == "batched" else 128,
        keys="channel64" if cache in ("prefix", "prefix_arena") else "bf16",
        values="token64" if cache in ("prefix", "prefix_arena") else "bf16",
        tail="bf16",
        layout="batched" if cache == "batched" else "grouped",
        labels=LABELS.copy(),
        timing=dict(
            batch=[1, 8, 32],
            width=[512, 4096, 16384, 32768],
            predicted=256,
            repeats=3,
            stability=2048,
        ),
    )


def weight_design():
    from copy import deepcopy

    from occ_distill.evaluation.full_w6_export import SCHEME

    return dict(design("batched"), cache="native", layout="standard", full_w6=deepcopy(SCHEME))


def validate(cfg):
    if "physical" in cfg["runtime"]:
        from occ_distill.evaluation import common_runtime

        return common_runtime.validate(cfg)
    if "matched" in cfg["runtime"]:
        from occ_distill.evaluation import matched_final

        return matched_final.validate(cfg)
    frozen_student.validate_parent(cfg)
    if (
        cfg.get("compression") != COMPRESS
        or (cfg["frozen"]["origin"] == 58 and cfg["runtime"].get("cache") != "prefix_arena")
        or (cfg["runtime"].get("cache") == "native" and cfg["frozen"]["origin"] != 44)
        or cfg["runtime"]
        != (
            weight_design()
            if cfg["runtime"].get("cache") == "native"
            else design(cfg["runtime"]["cache"])
        )
        or list(cfg["models"]) != LABELS
        or cfg["models"]["Loop"] != cfg["models"]["Packed"]
        or cfg["models"]["Tuned"] is not None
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
                "placement",
                "exam",
                "decode_plan",
                "prefix_study",
                "selection",
                "unseen",
            )
        )
    ):
        raise ValueError("Unpinned four-way inference trial")
    return {}


def paths(cfg, series):
    validate(cfg)
    frozen_student.source_profile(cfg, series)
    if "matched" in cfg["runtime"]:
        from occ_distill.evaluation import matched_final

        matched_final.basis(cfg, series)
    parent = identities(dict(cfg, models={"OCC": None, "Loop": cfg["models"]["Loop"]}), series)[
        "Loop"
    ]
    return dict(OCC=None, Loop=parent, Tuned=None, Packed=parent)


def teacher(label):
    if label not in LABELS:
        raise ValueError("Unknown combination of cache and weights")
    return label in ("OCC", "Tuned")


def mode(cfg, label):
    teacher(label)
    if "matched" in cfg["runtime"] and label == "Loop":
        return cfg["runtime"]["cache"]
    return cfg["runtime"]["cache"] if label in ("Tuned", "Packed") else "native"


def engine(cfg, label, root, folder):
    from occ_distill.evaluation.engine import Engine

    is_teacher = teacher(label)
    if is_teacher != (folder is None):
        raise ValueError("Wrong checkpoint for cache contrast")
    if "matched" in cfg["runtime"] and label == "Loop":
        # #53's initial projection starts from the original teacher.
        is_teacher, folder = True, None
    deploy = mode(cfg, label)
    if deploy in ("prefix", "prefix_arena"):
        from occ_distill.evaluation.prefix_engine import PrefixEngine

        return PrefixEngine(
            root,
            checkpoint=folder,
            backend="fused",
            teacher=is_teacher,
            fixed_workspace=deploy == "prefix_arena",
        )
    extra = {"cache_quantum": 128, "prefill_layout": "grouped"} if deploy == "grouped" else {}
    if deploy == "batched":
        extra = {"cache_quantum": 2048, "prefill_layout": "batched"}
    return (
        Engine(root, **extra)
        if is_teacher
        else Engine(root, group="Full", checkpoint=folder, **extra)
    )


def apply(model, cfg, label, previous=None):
    if "physical" in cfg["runtime"] and not teacher(label):
        from occ_distill.evaluation import common_runtime

        return common_runtime.apply(model, cfg, label, previous)
    if "matched" in cfg["runtime"] and label in ("Loop", "Tuned"):
        from occ_distill.evaluation import matched_final

        return matched_final.apply(model, cfg, label, previous)
    if teacher(label):
        receipt = None
        n = WEIGHTS
    else:
        receipt = frozen_student.replay(model, cfg)
        n = receipt["after"]
    if memory(model) != n:
        raise ValueError("Unexpected storage before measuring workload")
    record = dict(treatment="frozen_runtime", receipt=receipt, cache=mode(cfg, label), after=n)
    if "full_w6" in cfg["runtime"] and label in ("Tuned", "Packed"):
        from occ_distill.evaluation.full_w6_export import q, install

        sig, rows = install(model, verify=previous is None)
        record.update(treatment="full_w6", full_w6=sig, checks=rows, after=n - q.SAVED)
        if previous is not None:
            if dict(previous, checks=[]) != record or len(previous["checks"]) != 56:
                raise ValueError("Full-attention W6 transformation changed")
            return previous
    if previous is not None and record != previous:
        raise ValueError("Deployment changed between tasks")
    return record


def record_generation(engine, runner, tokenizer, label, suite):
    """Retain exact IDs before text filters, outside the separate timed processes."""
    import json
    import hashlib

    from occ_distill.runtime.io import atomic_json
    from occ_distill.runtime.paths import ROOT

    if "generate" in vars(engine) or label not in LABELS or suite not in ("tiny", "ruler"):
        raise ValueError("Invalid trace target")
    records = []
    native = engine.generate

    def observe(prompts, max_new, pad_id, eos_ids):
        outputs = native(prompts, max_new, pad_id, eos_ids)
        for prompt, ids in zip(prompts, outputs, strict=True):
            if not 0 < len(ids) <= max_new or any(token in eos_ids for token in ids[:-1]):
                raise ValueError("Invalid token stream")
            records.append(
                dict(
                    prompt_tokens=len(prompt),
                    prompt_sha256=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                    budget=int(max_new),
                    tokens=ids.copy(),
                    eos=ids[-1] in eos_ids,
                )
            )
        return outputs

    try:
        engine.generate = observe
        runner(engine, tokenizer, label)
    finally:
        del engine.generate
    atomic_json(ROOT / f"runs/transfer-replay-{label}-{suite}.json", records)
