"""Stage commands import CUDA and benchmark dependencies only when needed."""

import os
import sys
import time
import argparse
import traceback
from pathlib import Path
from importlib import import_module

STAGES = {
    "fetch": ("data.fetch", "main", []),
    "prepare-data": ("data.prepare", "prepare", []),
    "fetch-vendors": ("evaluation.vendors", "main", []),
    "prepare-eval": ("evaluation.prepare", "main", []),
    "initialize": ("training.reconstruction", "main", ["--initialize-only"]),
    "train": ("training.reconstruction", "main", ["--local-only"]),
    "match-predictions": ("training.reconstruction", "main", ["--prediction-only"]),
    "evaluate": ("evaluation.run", "main", []),
    "recover-network": ("training.network", "main", []),
    "distill-loop": ("training.loop_recovery", "main", []),
    "latency": ("evaluation.latency", "main", []),
    "generate": ("models.inference", "main", []),
    "tracker": ("web.server", "main", []),
    "backup": ("artifacts.backup", "main", []),
    "verify-environment": ("runtime.environment", "main", []),
}
EXPERIMENTS = {
    "initialize",
    "train",
    "match-predictions",
    "evaluate",
    "latency",
    "recover-network",
    "distill-loop",
}


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)

        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def main():
    parser = argparse.ArgumentParser(description="OCC-4B compression stages. See AGENTS.md.")
    parser.add_argument(
        "--workdir", type=Path, help="Artifact directory. Also OCC_DISTILL_WORKDIR."
    )
    parser.add_argument(
        "--comet", action="store_true", help="Use the configured online Comet project."
    )
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument(
        "arguments", nargs=argparse.REMAINDER, help="Arguments for the selected stage."
    )
    args = parser.parse_args()

    if args.stage in {"fetch", "prepare-data", "verify-environment"}:
        stage_parser = argparse.ArgumentParser(prog=f"occ-distill {args.stage}")
        stage_parser.parse_args(args.arguments)

    if args.workdir:
        os.environ["OCC_DISTILL_WORKDIR"] = str(args.workdir.expanduser().resolve())

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

    from occ_distill.runtime import tracking
    from occ_distill.runtime.paths import ROOT, ensure_directories

    help_only = "--help" in args.arguments or "-h" in args.arguments

    if args.stage in EXPERIMENTS and not args.comet and not help_only:
        parser.error(
            "Experiment stages require --comet and an online Comet project. See AGENTS.md."
        )

    ensure_directories()
    module, function, defaults = STAGES[args.stage]
    sys.argv = [f"occ-distill {args.stage}", *defaults, *args.arguments]
    logfile = {
        "initialize": "train",
        "match-predictions": "train",
        "evaluate": "eval",
        "prepare-data": "prepare",
    }.get(args.stage, args.stage)
    stdout, stderr = sys.stdout, sys.stderr

    with (ROOT / "logs" / f"{logfile}.log").open("a", buffering=1) as log:
        sys.stdout, sys.stderr = Tee(stdout, log), Tee(stderr, log)

        try:
            if args.comet and not help_only:
                tracking.start(args.stage)

            getattr(import_module(f"occ_distill.{module}"), function)()
        except Exception as error:
            from occ_distill.runtime.io import atomic_json

            traceback.print_exc()
            folder = "evaluation" if args.stage in {"evaluate", "latency"} else "current"
            atomic_json(
                ROOT / "runs" / folder / "status.json",
                {
                    "stage": f"Failed: {args.stage}",
                    "message": f"{type(error).__name__}: {error}",
                    "time": time.time(),
                    "failed": True,
                },
            )
            raise
        finally:
            try:
                tracking.finish()
            finally:
                sys.stdout, sys.stderr = stdout, stderr
