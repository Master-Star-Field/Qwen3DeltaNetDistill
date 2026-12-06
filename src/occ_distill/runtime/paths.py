"""Keep immutable configuration separate from downloaded and generated artifacts."""

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
CHECKOUT = PACKAGE_ROOT.parents[1]
_bundled_config = PACKAGE_ROOT / "config"
CONFIG_ROOT = (
    Path(
        os.environ.get(
            "OCC_DISTILL_CONFIG_DIR",
            str(_bundled_config if _bundled_config.exists() else CHECKOUT / "configs/distillation"),
        )
    )
    .expanduser()
    .resolve()
)
ROOT = Path(os.environ.get("OCC_DISTILL_WORKDIR", "artifacts/occ-distill")).expanduser().resolve()
VENDOR_ROOT = ROOT / "vendor"


def ensure_directories():
    for name in ("data", "runs/current", "runs/evaluation", "checkpoints", "logs", "vendor"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)
