"""Command line preview; no experiment is submitted or trained."""

import argparse
import json
from pathlib import Path

from occ.config import RunConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        config = RunConfig.load(args.config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not args.dry_run:
        parser.error("Training is not implemented. Use --dry-run to inspect the scaffold.")
    print(json.dumps(config.plan(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
