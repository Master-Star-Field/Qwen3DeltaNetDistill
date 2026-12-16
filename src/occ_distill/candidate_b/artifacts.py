"""Crash-safe receipts, isolated checkpoint rotation and stable online tracking."""

import os
import re
import json
import uuid
import shutil
from pathlib import Path
from contextlib import contextmanager
from urllib.parse import urlsplit

import torch

from .protocol import WORKTREE, sha, read, fingerprint


def atomic(file, obj):
    file = Path(file)
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(file.suffix + ".partial")
    with tmp.open("wb") as f:
        f.write(
            (json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
        )
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, file)


def log_record(path, row):
    with Path(path).open("a", encoding="utf8") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()


def source_hash():
    files = sorted((WORKTREE / "src/occ_distill").rglob("*.py"))
    return fingerprint({f.relative_to(WORKTREE).as_posix(): sha(f) for f in files})


def check_space(directory, gib):
    free = shutil.disk_usage(directory).free
    if free < gib * 2**30:
        raise OSError(f"free {free / 2**30:.1f} GiB, need {gib} GiB")
    return free


def check_teacher(folder, c):
    folder = Path(folder)
    pins = c["teacher"]
    if folder.name != pins["teacher_revision"]:
        raise ValueError("wrong OCC revision")
    expected = {
        "config.json": pins["teacher_config_sha256"],
        "model.safetensors.index.json": pins["teacher_index_sha256"],
        **pins["teacher_shards"],
    }
    if set(x.name for x in folder.glob("model-*.safetensors")) != set(pins["teacher_shards"]):
        raise ValueError("wrong shard set")
    for k, v in expected.items():
        if sha(folder / k) != v:
            raise ValueError(f"unverified teacher {k}")


class Checkpoint:
    """Only remove the immediately preceding, owned snapshot after publishing a valid successor."""

    def __init__(self, root, identity, min_free_gib=38):
        self.folder = Path(root) / "checkpoints"
        self.folder.mkdir(exist_ok=True)
        self.latest = self.folder / "latest.json"
        self.identity = identity
        self.min_free_gib = min_free_gib

    def current(self):
        if not self.latest.exists():
            return None
        info = read(self.latest)
        name = f"step-{info['step']:06d}.pt"
        if (
            info["identity"] != self.identity
            or info["file"] != name
            or not re.fullmatch("step-[0-9]{6}.pt", name)
        ):
            raise ValueError("unrelated checkpoint")
        file = self.folder / name
        if file.is_symlink() or sha(file) != info["sha256"]:
            raise ValueError("bad checkpoint digest")
        return info

    def save(self, model, opt, step, tokens):
        check_space(self.folder, self.min_free_gib)
        old = self.current()
        file = self.folder / f"step-{step:06d}.pt"
        if step < 1 or (old and old["step"] >= step) or file.is_symlink():
            raise ValueError("checkpoint is not a successor")
        tmp = file.with_suffix(".partial")
        obj = dict(
            identity=self.identity,
            step=step,
            tokens=tokens,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            rng=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if next(model.parameters()).is_cuda else None,
        )
        with tmp.open("wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        if file.exists():
            # A crash may have left an unreferenced generation, never replace a foreign run.
            stale = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
            if stale.get("identity") != self.identity or stale.get("step") != step:
                raise FileExistsError(file)
            del stale
        proof = dict(
            identity=self.identity, file=file.name, step=step, tokens=tokens, sha256=sha(tmp)
        )
        os.replace(tmp, file)
        atomic(self.latest, proof)
        if self.current() != proof:
            raise OSError("unverifiable checkpoint")
        if old:
            (self.folder / old["file"]).unlink()

    def restore(self, model, opt):
        info = self.current()
        if not info:
            raise FileNotFoundError("no confirmed checkpoint")
        obj = torch.load(
            self.folder / info["file"], map_location="cpu", mmap=True, weights_only=True
        )
        if any(info[k] != obj[k] for k in ("step", "tokens", "identity")):
            raise ValueError("checkpoint receipt mismatch")
        model.load_state_dict(obj["model"], strict=True)
        if opt is not None:
            opt.load_state_dict(obj["optimizer"])
            torch.set_rng_state(obj["rng"])
            if obj["cuda"] is not None:
                torch.cuda.set_rng_state(obj["cuda"])
        return info["step"], info["tokens"]


def valid_env(c):
    required = (
        "COMET_API_KEY",
        "COMET_WORKSPACE",
        "COMET_PROJECT_NAME",
        "COMET_MODE",
        "OCC_DISTILL_RUN_NAME",
    )
    if any(not os.getenv(k) for k in required):
        raise RuntimeError("online credentials and run name required in the worker environment")
    if (
        os.environ["COMET_PROJECT_NAME"] != "distill"
        or os.environ["COMET_MODE"] != "online"
        or os.environ["OCC_DISTILL_RUN_NAME"] != c["name"]
    ):
        raise RuntimeError("wrong destination or run name")


@contextmanager
def online(root, c, identity):
    valid_env(c)
    import comet_ml

    path = root / "runs/comet-b.json"
    workspace = os.environ["COMET_WORKSPACE"]
    info = (
        read(path)
        if path.exists()
        else dict(key=uuid.uuid4().hex, identity=identity, workspace=workspace)
    )
    if info["identity"] != identity or info["workspace"] != workspace:
        raise ValueError("cannot append to an unrelated experiment")
    atomic(path, info)
    exp = comet_ml.start(
        workspace=workspace,
        project_name="distill",
        experiment_key=info["key"],
        mode="get_or_create",
        online=True,
    )
    try:
        url = urlsplit(exp.url)
        if (
            exp.get_key() != info["key"]
            or url.scheme != "https"
            or url.hostname not in ("www.comet.com", "comet.com", "www.comet.ml", "comet.ml")
            or url.path.rstrip("/").split("/")[-3:] != [workspace, "distill", info["key"]]
        ):
            raise RuntimeError("unexpected experiment identity")
        exp.set_name(c["name"])
        exp.log_parameters(
            dict(
                candidate=c["candidate"],
                steps=c["steps"],
                tokens=c["tokens"],
                ranks=str(c.get("rank_grid", c["ranks"])),
                identity=identity,
                seed=c["seed"],
            )
        )
        if "rank_transfer" in c:
            exp.log_parameters(
                {
                    "ranks/parent": c["rank_transfer"]["parent"],
                    "ranks/plan_sha256": fingerprint(c["rank_plan"]),
                    "ranks/transfers": len(c["rank_plan"]["moves"]),
                    "ranks/packed_bytes": c["rank_transfer"]["packed_bytes"],
                }
            )
        if "study" in c:
            exp.log_parameters(
                {
                    **{
                        f"study/{k}": v
                        for k, v in c["study"].items()
                        if k not in {"base_release", "name"}
                    },
                    "study/data_config_sha256": c["data_config_sha256"],
                }
            )
        info["url"] = exp.url
        atomic(path, info)
        print("comet_url=" + exp.url, flush=True)
        yield exp
    finally:
        exp.end()


def seal(root, *, training_only=False):
    checks = {"binding.json": sha(root / "binding.json")}
    for name in ("runs", "checkpoints", "exports"):
        for f in sorted((root / name).rglob("*")):
            if f.is_file() and not f.name.endswith((".tmp", ".partial")):
                checks[f.relative_to(root).as_posix()] = sha(f)
    if training_only:
        # Progress and tracking are mutable when a later, separately authorized
        # evaluation is started. Protect the immutable training inputs/outputs.
        checks = {
            k: v for k, v in checks.items() if k not in {"runs/progress.json", "runs/comet-b.json"}
        }
        atomic(root / "training-sums.json", checks)
        atomic(
            root / "TRAINED",
            dict(
                sha256=sha(root / "training-sums.json"),
                policy=fingerprint(read(root / "exports/policy.json")),
            ),
        )
        return
    atomic(root / "SHA256SUMS.json", checks)
    atomic(root / "COMPLETE", dict(sha256=sha(root / "SHA256SUMS.json")))


def verify_training(root):
    proof = read(root / "TRAINED")
    sums = root / "training-sums.json"
    if (
        sha(sums) != proof["sha256"]
        or fingerprint(read(root / "exports/policy.json")) != proof["policy"]
    ):
        raise ValueError("wrong trained snapshot")
    for key, sig in read(sums).items():
        f = root / key
        if root not in f.parents or f.resolve(strict=True) != f or sha(f) != sig:
            raise ValueError("modified training artifact")
