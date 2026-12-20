"""Record the installed numerical runtime and verify the pinned model implementation."""

import sys
import json
import platform
import subprocess
from importlib.metadata import distribution

from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.paths import ROOT, CONFIG_ROOT


def main():
    import torch

    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("The pinned distillation runtime uses Python 3.12.")

    if platform.system() != "Linux" or not torch.cuda.is_available():
        raise RuntimeError("Training and inference require Linux with a CUDA GPU.")

    lock = json.loads((CONFIG_ROOT / "sources.lock.json").read_text())
    packages = {
        "transformers": "huggingface/transformers",
        "flash-linear-attention": "fla-org/flash-linear-attention",
    }
    versions = {}

    for package, repository in packages.items():
        installed = distribution(package)
        source = json.loads(installed.read_text("direct_url.json") or "{}")
        commit = source.get("vcs_info", {}).get("commit_id")

        if commit != lock["github"][repository]["revision"]:
            raise RuntimeError(
                f"Install the pinned revision of {package} using scripts/distillation/install.sh."
            )

        versions[package] = {"version": installed.version, "commit": commit}

    if torch.__version__ != "2.9.1+cu128":
        raise RuntimeError(f"Expected torch 2.9.1+cu128, found {torch.__version__}.")

    from occ_distill.models.blocks import State
    from occ_distill.evaluation.engine import Engine

    report = {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "packages": versions,
        "imports": [State.__name__, Engine.__name__],
    }
    atomic_json(ROOT / "runs/environment.json", report)
    frozen = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (ROOT / "runs/environment.freeze.txt").write_text(frozen)
    print(json.dumps(report, indent=2))
