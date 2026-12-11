"""Atomic rolling checkpoints for one-epoch global recovery."""

import json
from pathlib import Path

import torch

from occ_distill.runtime.io import sha256, atomic_json


def save_resume(folder, groups, optimizer, step, identity):
    folder.mkdir(parents=True, exist_ok=True)
    pointer = folder / "latest.json"
    old = json.loads(pointer.read_text()) if pointer.exists() else None
    target = folder / f"step-{step}.pt"
    temporary = target.with_suffix(".tmp")
    torch.save(
        {"groups": groups.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
        temporary,
    )
    temporary.replace(target)
    atomic_json(pointer, {"file": target.name, "sha256": sha256(target), "identity": identity})
    if old and old["file"] != target.name:
        previous = folder / old["file"]
        if (
            previous.parent == folder
            and previous.name.startswith("step-")
            and previous.suffix == ".pt"
        ):
            previous.unlink(missing_ok=True)
    return pointer


def load_resume(pointer, identity):
    pointer = Path(pointer)
    entry = json.loads(pointer.read_text())
    if entry["identity"] != identity:
        raise ValueError("Recovery checkpoint does not match the data, source weights or profile")
    filename = entry["file"]
    if Path(filename).name != filename or not filename.startswith("step-"):
        raise ValueError("Invalid recovery checkpoint filename")
    target = pointer.parent / filename
    if sha256(target) != entry["sha256"]:
        raise ValueError("Recovery checkpoint failed SHA256 verification")
    return torch.load(target, map_location="cpu", mmap=True, weights_only=True)
