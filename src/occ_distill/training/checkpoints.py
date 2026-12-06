import json
import time
import shutil
import hashlib
from pathlib import Path

from occ_distill.runtime.paths import ROOT, CONFIG_ROOT
from occ_distill.runtime.events import emit, atomic_json


def cpu_tree(value):
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu()

    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}

    if isinstance(value, list):
        return [cpu_tree(item) for item in value]

    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)

    return value


def save_checkpoint(groups, optimizers, name, progress, milestone=False):
    import torch

    root = ROOT / "checkpoints"
    root.mkdir(exist_ok=True)
    destination = root / name
    temporary = root / (name + ".writing")

    if destination.exists():
        raise FileExistsError(f"Checkpoint already exists: {destination}")

    temporary.mkdir(exist_ok=True)
    started = time.monotonic()
    payload = {
        "groups": cpu_tree(groups.state_dict()),
        "progress": progress,
        "optimizers": [cpu_tree(optimizer.state_dict()) for optimizer in optimizers]
        if optimizers
        else None,
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
    }
    torch.save(payload, temporary / "training.pt")
    del payload
    from occ_distill.runtime.io import sha256

    weights_sha256 = sha256(temporary / "training.pt")
    provenance = {
        "name": name,
        "progress": progress,
        "milestone": milestone,
        "created_at": time.time(),
        "training_sha256": weights_sha256,
        "protocol_sha256": hashlib.sha256((CONFIG_ROOT / "training.json").read_bytes()).hexdigest(),
    }

    for source in [
        CONFIG_ROOT / "training.json",
        CONFIG_ROOT / "sources.lock.json",
        ROOT / "data/manifest.json",
        ROOT / "runs/channel-selection.json",
        ROOT / "runs/gpu-checks.json",
    ]:
        if source.exists():
            filename = (
                "data-manifest.json" if source == ROOT / "data/manifest.json" else source.name
            )
            shutil.copy2(source, temporary / filename)

    atomic_json(temporary / "manifest.json", provenance)
    (temporary / "READY").write_text("complete\n")

    if milestone:
        (temporary / "BACKUP").touch()

    temporary.rename(destination)
    atomic_json(root / "latest.json", {"path": destination.name, **provenance})
    emit(
        "checkpoint",
        message=f"Saved {name}",
        path=str(destination),
        seconds=time.monotonic() - started,
        milestone=milestone,
    )
    # Keep one rolling checkpoint and all named milestones.
    for old in root.glob("local-*"):
        if (
            old.is_dir()
            and old != destination
            and (old / "READY").exists()
            and not (old / "BACKUP").exists()
        ):
            shutil.rmtree(old)

    return destination


def resolve_checkpoint(explicit=None):
    """Resolve new relative pointers and historical absolute pointers after relocation."""

    if explicit is not None:
        folder = Path(explicit).expanduser().resolve()
    else:
        pointer = ROOT / "checkpoints/latest.json"

        if not pointer.exists():
            return None

        saved = Path(json.loads(pointer.read_text())["path"])
        folder = ROOT / "checkpoints" / saved.name

    if not (folder / "READY").is_file() or not (folder / "training.pt").is_file():
        raise FileNotFoundError(f"A completed checkpoint is required: {folder}")

    return folder
