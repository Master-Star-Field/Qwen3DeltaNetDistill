"""Tie resumable evaluation artifacts to one model, dataset and implementation."""

import json
import time

from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.paths import ROOT, CONFIG_ROOT, PACKAGE_ROOT


def record_evaluation(
    checkpoint, models, *, remove_group=False, wrr_extra_reads=None, wrr_prefill_chunk=None
):
    from pathlib import Path

    destination = ROOT / "runs/evaluation/provenance.json"
    identity = {
        "config_sha256": {path.name: sha256(path) for path in sorted(CONFIG_ROOT.glob("*.json"))},
        "implementation_sha256": {
            str(path.relative_to(PACKAGE_ROOT)): sha256(path)
            for path in sorted(PACKAGE_ROOT.rglob("*.py"))
            if path.parts[-2] in {"evaluation", "models", "runtime"}
        },
        "prepared_sha256": sha256(ROOT / "data/evaluation/prepared.json"),
    }

    if remove_group:
        identity["intervention"] = "drop-three-gdn-blocks"
        identity["teacher_path_sha256"] = sha256(ROOT / "runs/model-path.txt")
    elif any(model != "OCC" for model in models):
        identity["checkpoint_sha256"] = sha256(Path(checkpoint) / "training.pt")
        selection = Path(checkpoint) / "channel-selection.json"
        if selection.is_file():
            identity["architecture_sha256"] = sha256(selection)
        if not selection.exists() or json.loads(selection.read_text()).get("variant") == "wrr":
            identity["wrr_extra_reads"] = 2 if wrr_extra_reads is None else wrr_extra_reads
            identity["wrr_prefill_chunk"] = wrr_prefill_chunk

    previous = json.loads(destination.read_text()) if destination.exists() else {}
    old_identity = previous.get("identity", {})

    for key, value in old_identity.items():
        if key in identity and identity[key] != value:
            raise RuntimeError(f"Evaluation {key} changed. Use a separate artifact directory.")

    atomic_json(destination, {"identity": {**old_identity, **identity}, "updated_at": time.time()})
