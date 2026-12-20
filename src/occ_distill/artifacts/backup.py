"""Copy milestone checkpoints and immutable evaluation snapshots through rclone."""

import os
import json
import time
import tarfile
import argparse
import tempfile
import subprocess
from pathlib import Path

from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.paths import ROOT, CHECKOUT


def rclone(*arguments):
    command = ["rclone"]

    if os.environ.get("OCC_DISTILL_RCLONE_CONFIG"):
        command.extend(["--config", os.environ["OCC_DISTILL_RCLONE_CONFIG"]])

    subprocess.run([*command, *map(str, arguments)], check=True)


def verified_copy(source, destination, *options):
    rclone("copy", source, destination, *options)
    rclone("check", source, destination, "--one-way", *options)


def checkpoints(remote):
    for marker in sorted((ROOT / "checkpoints").glob("*/BACKUP")):
        folder = marker.parent
        receipt_path = folder / "UPLOADED.json"
        receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
        destination = f"{remote}/checkpoints/{folder.name}"

        if not (folder / "READY").is_file() or receipt.get("destination") == destination:
            continue

        atomic_json(
            ROOT / "runs/current/backup.json", {"status": "uploading", "message": folder.name}
        )
        verified_copy(folder, destination, "--exclude", "UPLOADED.json")
        receipt = {"destination": destination, "verified_at": time.time()}
        atomic_json(receipt_path, receipt)
        atomic_json(
            ROOT / "runs/current/backup.json",
            {"status": "verified", "message": folder.name, **receipt},
        )


def evaluation(remote):
    with tempfile.TemporaryDirectory(prefix="occ-evaluation-") as temporary:
        folder = Path(temporary)
        archive = folder / "evaluation-latest.tar.gz"

        with tarfile.open(archive, "w:gz") as stream:
            for name in [
                "src/occ_distill",
                "configs/distillation",
                "scripts/distillation",
                "requirements",
                "tests/distillation",
                "docs/distillation.md",
            ]:
                path = CHECKOUT / name

                if path.exists():
                    stream.add(
                        path,
                        arcname="code/" + name,
                        filter=lambda entry: None if "__pycache__" in entry.name else entry,
                    )

            for name in ["AGENTS.md", "README.md", "pyproject.toml", "uv.lock"]:
                if (CHECKOUT / name).is_file():
                    stream.add(CHECKOUT / name, arcname="code/" + name)

            for directory in [ROOT / "runs", ROOT / "data"]:
                for path in sorted(directory.rglob("*")):
                    if path.is_file() and path.suffix in {".json", ".jsonl", ".txt"}:
                        if {"raw", "bm25", "browsecomp-corpus", "calibration-cache"}.intersection(
                            path.relative_to(ROOT).parts
                        ):
                            continue

                        stream.add(path, arcname=str(path.relative_to(ROOT)))

            essays = ROOT / "vendor/RULER/scripts/data/synthetic/json/PaulGrahamEssays.json"

            if essays.is_file():
                stream.add(essays, arcname="assets/PaulGrahamEssays.json")

        receipt = {
            "destination": f"{remote}/evaluation/latest",
            "archive_sha256": sha256(archive),
            "created_at": time.time(),
            "bytes": archive.stat().st_size,
        }
        atomic_json(folder / "manifest.json", receipt)
        verified_copy(folder, receipt["destination"])
        receipt["verified_at"] = time.time()
        atomic_json(ROOT / "runs/evaluation/backup.json", receipt)
        print(json.dumps(receipt), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["all", "checkpoints", "evaluation"], default="all")
    parser.add_argument("--once", action="store_true", help="Copy and verify once, then exit.")
    parser.add_argument("--interval", type=int, default=120)
    args = parser.parse_args()
    remote = os.environ.get("OCC_DISTILL_BACKUP_REMOTE", "").rstrip("/")

    if not remote or ":" not in remote:
        parser.error(
            "Set OCC_DISTILL_BACKUP_REMOTE to an rclone remote and run-specific directory."
        )

    if args.interval < 1:
        parser.error("--interval must be positive.")

    while True:
        try:
            if args.scope in {"all", "checkpoints"}:
                checkpoints(remote)

            if args.scope in {"all", "evaluation"}:
                evaluation(remote)
        except Exception as error:
            if args.once:
                raise

            print(f"Backup retry pending: {type(error).__name__}", flush=True)

        if args.once:
            return

        time.sleep(args.interval)
