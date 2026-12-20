import hashlib

import torch

from occ_distill.data.prepare import load_records
from occ_distill.models.blocks import State, block_forward, masks_and_rope
from occ_distill.runtime.events import ROOT, emit, status, atomic_json


@torch.no_grad()
def collect_states(teacher):
    directory = ROOT / "checkpoints/recurrent-diagnostics"

    if (directory / "READY").exists():
        return

    directory.mkdir(exist_ok=True)
    rows = load_records("train")
    selected = []

    for component in range(4):
        candidates = [
            row for row in rows if row["component"] == component and len(row["ids"]) >= 16
        ]
        candidates.sort(
            key=lambda row: hashlib.sha256(("diagnostic|" + row["record_id"]).encode()).hexdigest()
        )
        selected.extend(candidates[:8])

    assert len(selected) == 32
    status(
        "Saving recurrent-state diagnostics",
        message="Four exact prefix checkpoints for 32 training conversations",
    )
    manifest = []

    for index, row in enumerate(selected):
        ids = torch.tensor([row["ids"]], device="cuda")
        lengths = torch.tensor([ids.shape[1]], device="cuda")
        positions = [round(ids.shape[1] * fraction) for fraction in [0.25, 0.5, 0.75, 1.0]]
        state = State()
        snapshots = []
        offset = 0

        for end in positions:
            while offset < end:
                stop = min(offset + 2048, end)

                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hidden, valid, attention, rope = masks_and_rope(
                        teacher, ids[:, offset:stop], lengths, offset
                    )

                    for block in teacher.layers[:31]:
                        hidden = block_forward(block, hidden, state, valid, attention, rope)

                offset = stop
                state.detach()

            snapshots.append(
                {
                    "prefix_tokens": end,
                    "recurrent": {key: value.cpu() for key, value in state.recurrent.items()},
                    "convolution": {key: value.cpu() for key, value in state.conv.items()},
                }
            )

        path = directory / f"conversation-{index:02d}.pt"
        torch.save(
            {"record_id": row["record_id"], "component": row["component"], "snapshots": snapshots},
            path,
        )
        manifest.append(
            {
                "file": path.name,
                "record_id": row["record_id"],
                "positions": positions,
                "bytes": path.stat().st_size,
            }
        )
        emit("diagnostic_saved", record=index, tokens=ids.numel())

    total = sum(item["bytes"] for item in manifest)
    assert total < 8 * 2**30
    atomic_json(
        directory / "manifest.json",
        {"conversations": manifest, "bytes": total, "state_dtype": "float32"},
    )
    (directory / "READY").touch()
    (directory / "BACKUP").touch()
