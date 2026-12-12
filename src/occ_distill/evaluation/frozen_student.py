"""Replay a measured student without tuning on the evaluation set or loading its scores.

The pin contains a small, lossless subset of the transformation receipt. Its
hashes include the exact weight bytes and any scales, depth maps and layouts.
The only files read from a previous run are its launch profile and, if needed,
its training-only moments. Neither new activation fitting nor layout search is allowed.
"""

import re
from pathlib import Path

from occ_distill.evaluation import full_w6_export
from occ_distill.runtime.io import sha256
from occ_distill.runtime.paths import ROOT
from occ_distill.evaluation.vocab_export import CONFIG, PARENT, SAVING, CONTROL_BYTES
from occ_distill.evaluation.fixed_partition import SHAPES
from occ_distill.evaluation.paired_reasoning import read
from occ_distill.evaluation.core_intervention import COORDINATES
from occ_distill.evaluation.compiled_intervention import verify_layout

BEFORE = 6664313120
ORIGINS = {
    29: ("compiled_int8", CONTROL_BYTES),
    58: (full_w6_export.NAME, full_w6_export.AFTER),
    43: ("joint_lowbits", BEFORE - COORDINATES * 130 // 32),
    44: ("compiled_tied_w8", CONTROL_BYTES - SAVING),
    51: ("shared_tied_w8", BEFORE - COORDINATES * 94 // 32 - SAVING),
    45: ("shared_866", BEFORE - COORDINATES * 94 // 32),
}
AUX = {"rows", "screen", "check", "distortion"}
SOURCE = "annekov_sid_noise_test_26/checkpoints/candidate-256"


def digest(x):
    return isinstance(x, str) and re.fullmatch(r"[a-f0-9]{64}", x) is not None


def signature(info):
    return {k: v for k, v in info.items() if k not in AUX}


def validate_receipt(pin):
    if set(pin) != {"origin", "config_sha256", "receipt"} or not digest(pin["config_sha256"]):
        raise ValueError("Invalid source pin")
    n = pin["origin"]
    if type(n) is not int or n not in ORIGINS:
        raise ValueError("Unknown frozen deployment")
    method, after = ORIGINS[n]
    data = pin["receipt"]
    if n == 58:
        if set(data) != {"treatment", "before", "after", "saved", "parent", "full_w6"}:
            raise ValueError("Incomplete W6 receipt")
        validate_receipt(
            dict(origin=44, receipt=data["parent"], config_sha256=pin["config_sha256"])
        )
        sig = data["full_w6"]
        if (
            set(sig) != {"raw_sha256", "weights_sha256", "plan_sha256"}
            or not all(digest(x) for x in sig.values())
            or sig["plan_sha256"] != full_w6_export.PLAN
            or data != full_w6_export.combined(data["parent"], sig)
        ):
            raise ValueError("Invalid W6 transformation")
        return
    table = n in (44, 51)
    hashes = (
        {"core_sha256", "offsets_sha256"} if not table else {"baseline", "offsets", "table_sha256"}
    )
    if n in (43, 45, 51):
        hashes.add("calibration_sha256")
    required = {"treatment", "before", "after"} | hashes
    if not table:
        required.add("saved")
    if n not in (45, 51):
        required.add("layout")
    if (
        set(data) != required
        or data["treatment"] != method
        or data["before"] != ({44: CONTROL_BYTES, 51: ORIGINS[45][1]}.get(n, BEFORE))
        or data["after"] != after
        or (not table and data["saved"] != BEFORE - after)
        or not all(digest(data[k]) for k in hashes)
    ):
        raise ValueError("Unknown or incomplete deployment receipt")
    if n not in (45, 51):
        if any(set(row) != {"key", "selected"} for row in data["layout"]):
            raise ValueError("Unexpected kernel metadata")
        verify_layout(data["layout"], SHAPES)


def selected_runtime(frozen, decision):
    """Preserve the deployed combination that was actually evaluated."""
    origin = frozen["origin"]
    n = decision["candidate"]
    mode = decision["cache"]
    if type(n) is not int or origin not in ORIGINS:
        return False
    if mode == "native":
        return n == origin
    if origin == 58 or n == 60:
        return n == 60 and origin == 58 and mode == "prefix_arena"
    return (
        n in (46, 48, 49, 57)
        and {46: "prefix", 48: "prefix_arena", 49: "grouped", 57: "batched"}[n] == mode
    )


def validate_parent(cfg):
    validate_receipt(cfg["frozen"])
    if (
        cfg["active_groups"] != list(range(8))
        or cfg["teacher_config_sha256"] != CONFIG
        or cfg["models"]["OCC"] is not None
        or cfg["models"]["Loop"]["training.pt"] != PARENT
        or cfg["models"]["Loop"]["folder"] != SOURCE
        or cfg["seed"] != 2926
    ):
        raise ValueError("Different teacher or student")


def verified(path, expected):
    if path.resolve() != path or not path.is_file() or sha256(path) != expected:
        raise ValueError("Unsafe path or file has changed")


def source_profile(cfg, series):
    """Read only allowlisted non-score inputs and prove identity before scoring."""
    from occ_distill.evaluation.transfer_suite import validate

    validate_parent(cfg)
    frozen = cfg["frozen"]
    n = frozen["origin"]
    path = Path(series) / f"annekov_sid_noise_test_{n}" / "runs"
    profile = path / "probe-config.json"
    verified(profile, frozen["config_sha256"])
    base = read(profile)
    validate(base)
    keys = (
        "active_groups",
        "seed",
        "tokenizer_sha256",
        "teacher_config_sha256",
        "teacher_index_sha256",
        "teacher_shards",
        "teacher_revision",
        "inputs",
        "evaluation_files",
        "manifest_sha256",
    )
    if n == 58:
        if (
            any(base[k] != cfg[k] for k in keys)
            or base.get("runtime", {}).get("full_w6") != full_w6_export.SCHEME
            or base["models"]["Loop"] != cfg["models"]["Loop"]
            or base["frozen"]["origin"] != 44
            or base["frozen"]["receipt"] != frozen["receipt"]["parent"]
        ):
            raise ValueError("Unpinned input to W6")
        source_profile(base, series)
        return base
    if (
        any(base[k] != cfg[k] for k in keys)
        or list(base["models"]) != ["OCC", "Loop", "Packed"]
        or base["models"]["Packed"] != cfg["models"]["Loop"]
        or base["models"]["Loop"] != cfg["models"]["Loop"]
        or ("vocabulary" in base) != (n in (44, 51))
        or base["compression"]
        != {"Packed": ({44: "compiled_int8", 51: "shared_866"}.get(n, ORIGINS[n][0]))}
    ):
        raise ValueError("Source profile incompatible with a frozen replay")
    if n in (43, 45, 51):
        verified(path / "activation-stats.json", frozen["receipt"]["calibration_sha256"])
    return base


def prepare_stats(cfg, series, out):
    """Local copy preserves the verified calibration hash, including JSON whitespace."""
    pin = cfg["frozen"]
    validate_receipt(pin)
    n = pin["origin"]
    if n not in (43, 45, 51):
        return
    src = Path(series) / f"annekov_sid_noise_test_{n}" / "runs" / "activation-stats.json"
    expected = pin["receipt"]["calibration_sha256"]
    verified(src, expected)
    out = Path(out)
    if out.resolve() != out:
        raise ValueError("Unexpected output link")
    if not out.exists():
        with out.open("xb") as writer:
            writer.write(src.read_bytes())
    verified(out, expected)


def replay(model, cfg):
    """Construct exactly the validated model or fail before computing a score."""
    from occ_distill.evaluation.loader_probe import memory
    from occ_distill.evaluation.vocab_export import export_vocab
    from occ_distill.evaluation.transfer_suite import export_model
    from occ_distill.evaluation.lowbit_calibration import FILE

    base = source_profile(cfg, ROOT.parent)
    prepare_stats(cfg, ROOT.parent, FILE)
    pin = cfg["frozen"]
    receipt = pin["receipt"]
    if pin["origin"] == 58:
        parent = replay(model, base)
        sig, _ = full_w6_export.install(model, verify=False)
        report = full_w6_export.combined(parent, sig)
    elif pin["origin"] in (44, 51):
        report = export_vocab(model, base, "Packed", receipt)
    else:
        previous = dict(receipt, rows=[])
        if "layout" in receipt:
            previous["screen"] = []
        report = export_model(model, base, previous)
    if signature(report) != receipt or memory(model) != receipt["after"]:
        raise ValueError("Replayed storage or digest differs from the original")
    return receipt
