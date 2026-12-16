"""Dispatch entry point for the prepared B release. Default operation is validation."""

import gc
import os
import time
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from .audit import BUNDLE, panel_ready, verify_lock, check_search, tokenizer_at, audit_prompts
from .model import Student
from .study import profiles
from .packing import restore, descriptor, validate_size
from .routing import Router
from .protocol import WORKTREE, sha, read, fingerprint
from .admission import require, physical, exclusive, check_source
from .artifacts import (
    seal,
    atomic,
    online,
    valid_env,
    check_space,
    source_hash,
    check_teacher,
    verify_training,
)


def disk_threshold(root, c, phase):
    if phase not in ("resume", "evaluate"):
        return c["min_free_GiB"]
    if c["checkpoint_interval"]:
        return 48
    # With final exports only, a committed student is the first restart point.
    require((root / "exports/student.json").is_file(), "no final export, restart as a fresh job")
    return 4


def inputs(c, phase, *, data_config=None):
    allowed = physical(Path(os.environ["OCC_ALLOWED_ROOT"]))
    require(allowed != allowed.parent, "invalid allowed root")
    series = physical(Path(os.environ["OCC_B_SERIES"]), allowed)
    checkout = physical(WORKTREE, allowed)
    require(Path.cwd() == checkout, "expected source checkout")
    receipt = check_source(checkout, plus="study" in c)
    base = physical(series / "tri6_lag", allowed)
    pointer = physical(base / "runs/model-path.txt", allowed)
    model = Path(pointer.read_text().strip()).resolve(strict=True)
    expected = allowed.parent / "artifacts/tri6_lag/hf/hub/models--occ-ai--OCC-4B/snapshots"
    require(model == expected / c["teacher"]["teacher_revision"], "unapproved model location")
    check_teacher(model, c)
    data = physical(series / "candidate-b-106", allowed)
    panel = physical(data / "evaluation", allowed)
    panel_ready(panel, model)
    release = physical(data / "release.json", data)
    lock = read(release)
    release_sha = sha(release)
    require((checkout / "release.sha256").read_text().strip() == release_sha, "unapproved dataset")
    if "study" in c:
        require(
            data_config is not None and fingerprint(data_config) == c["data_config_sha256"],
            "wrong parent corpus",
        )
    elif data_config is not None:
        require(data_config == c, "unexpected alternate corpus")
    corpus = verify_lock(data, c if data_config is None else data_config, lock)
    tk = tokenizer_at(model)
    require(fingerprint(audit_prompts(panel, tk)) == lock["prompts"], "unapproved prompts")
    check_search(physical(series / BUNDLE, allowed), panel)
    holdout = (base / "data/test.jsonl").resolve(strict=True)
    require(allowed in holdout.parents and holdout.is_file(), "missing latency inputs")
    root = series / c["name"]
    require(
        Path(os.environ["OCC_DISTILL_WORKDIR"]) == root and not root.is_symlink(),
        "mismatched output path",
    )
    fixed = dict(code=source_hash(), release=release_sha, timing=sha(holdout), manifest=receipt)
    if "rank_transfer" in c:
        from .rank_transfer import resolve

        parent = fingerprint(dict(fixed, profile=profiles(True)[1]))
        resolved = resolve(c, series, corpus, parent)
        c.update(rank_grid=resolved["rank_grid"], rank_plan=resolved["rank_plan"])
    identity = fingerprint(dict(fixed, profile=c))
    if phase in ("resume", "evaluate"):
        physical(root, series)
        require(
            not (root / "COMPLETE").exists()
            and read(root / "binding.json")["identity"] == identity,
            "resume requires the original, incomplete job",
        )
        for k in ("runs", "checkpoints", "logs", "data", "tmp", "exports"):
            physical(root / k, root)
        require(
            (root / "data/evaluation").resolve(strict=True) == panel
            and (root / "data/test.jsonl").resolve(strict=True) == holdout
            and (root / "runs/model-path.txt").read_text().strip() == str(model),
            "changed resume inputs",
        )
        if phase == "evaluate":
            require((root / "runs/independent.json").is_file(), "no completed locked router")
            verify_training(root)
    elif phase != "check-inputs":
        require(not root.exists(), "fresh jobs require a new output path")
    check_space(series, disk_threshold(root, c, phase))
    return allowed, series, receipt, release_sha, root, model, holdout, corpus, panel, tk, identity


def intended_action(root, phase):
    """Resuming a training-only request must never opt the user into benchmarks."""
    if phase not in ("resume", "evaluate"):
        return phase
    origin = read(root / "binding.json")["action"]
    require(origin in ("execute", "train-only"), "unknown original action")
    if phase == "evaluate":
        require(
            origin == "train-only" and (root / "TRAINED").is_file(),
            "evaluation requires a sealed training-only job",
        )
        return "evaluate"
    require(not (root / "TRAINED").exists(), "training already complete, use --evaluate")
    return origin


def prepare(root, identity, model, holdout, panel, dispatch, c, action):
    if not root.exists():
        root.mkdir()
        for k in ("runs", "checkpoints", "logs", "data", "tmp", "exports"):
            (root / k).mkdir()
        (root / "data/test.jsonl").symlink_to(holdout)
        (root / "data/evaluation").symlink_to(panel, target_is_directory=True)
        (root / "runs/model-path.txt").write_text(str(model) + "\n")
        atomic(
            root / "binding.json",
            dict(identity=identity, config=c, action=action, panel=sha(panel / "panel.json")),
        )
    atomic(root / "runs" / f"allocation-{time.time_ns()}.json", dispatch)
    for key in ("TMPDIR", "TRITON_CACHE_DIR", "XDG_CACHE_HOME"):
        folder = Path(os.environ[key])
        require(
            root in folder.parents and folder.resolve() == folder, "bad cache or temporary path"
        )
        folder.mkdir(exist_ok=True, parents=True)


def load_locked(root, teacher, identity, ranks=None):
    out = root / "exports"
    info = read(out / "policy.json")
    if (
        info["student"]["identity"] != identity
        or info["router"] != descriptor(out / "router.safetensors")
        or info["calibration_sha"] != fingerprint(read(out / "calibration.json"))
        or read(root / "runs/independent.json")["binding"] != fingerprint(info)
    ):
        raise ValueError("policy identity mismatch")
    validate_size(info["student"]["packed"], info["router"])
    student = Student(teacher, None, ranks=ranks).bfloat16()
    restore(student, out / "packed.safetensors", info["student"]["packed"], packed=True)
    return student, info


def execute(root, c, corpus, panel, tk, identity, phase, exp):
    from occ_distill.models.blocks import load_teacher
    from occ_distill.evaluation.engine import Engine

    from .train import prepare_export
    from .evaluate import timings, run_evaluation
    from .router_stage import run_router

    torch.set_num_threads(6)
    if (
        not torch.cuda.is_available()
        or torch.cuda.device_count() != 1
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("one authorized BF16 CUDA worker required")
    teacher, _ = load_teacher(root)
    if phase == "evaluate":
        student, info = load_locked(root, teacher, identity, c.get("rank_grid"))
    else:
        student, receipt = prepare_export(root, c, teacher, corpus, identity, exp)
        info = run_router(root, c, teacher, student, corpus, receipt, exp)
        if c.get("study", {}).get("rank_probe_per_domain", 0):
            from .rank_probe import diagnose

            diagnose(root, c, info, teacher, student, corpus, exp)
        if phase == "train-only":
            print(
                "Training and policy frozen. Evaluation is a separate worker command.", flush=True
            )
            return
    rotary = teacher.rotary_emb
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    router = Router().bfloat16()
    router.load_state_dict(load_file(root / "exports/router.safetensors"), strict=True)
    router.eval().requires_grad_(False)
    run_evaluation(root, c, info, student, rotary, router, tk, panel, exp)
    del student, router, rotary
    gc.collect()
    torch.cuda.empty_cache()
    if not (root / "runs/timing/OCC.json").is_file():
        original = Engine(root)
        try:
            timings(root, original, tk, "OCC", c, exp)
        finally:
            original.close()
    atomic(root / "runs/progress.json", dict(phase="complete", done=c["steps"], total=c["steps"]))


def main():
    parser = argparse.ArgumentParser()
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument(
        "--b-plus",
        action="store_true",
        help="Use the separate B+ recipe and original frozen corpus",
    )
    variant.add_argument(
        "--b-rank", action="store_true", help="Use the sealed B+ train-only rank study"
    )
    mode = parser.add_mutually_exclusive_group()
    for k in ("execute", "resume", "train-only", "evaluate", "check-inputs"):
        mode.add_argument("--" + k, action="store_const", dest="phase", const=k)
    args = parser.parse_args()
    phase = args.phase or "check-inputs"
    data_config, c = profiles(args.b_plus, rank=args.b_rank)
    verified = inputs(c, phase, data_config=data_config) if "study" in c else inputs(c, phase)
    allowed, series, manifest, release, root, model, holdout, corpus, panel, tk, identity = verified
    if phase == "check-inputs":
        print("Verified local inputs", identity, "No GPU action or tracking.")
        return
    action = intended_action(root, phase)
    valid_env(c)
    with exclusive(allowed, series, manifest, release, c["name"], phase) as dispatch:
        prepare(root, identity, model, holdout, panel, dispatch, c, action)
        with online(root, c, identity) as exp:
            execute(root, c, corpus, panel, tk, identity, action, exp)
        seal(root, training_only=action == "train-only")
        print("Verified completion", phase, flush=True)


if __name__ == "__main__":
    main()
