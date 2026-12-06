import json
import time

from occ_distill.runtime import tracking
from occ_distill.runtime.io import atomic_json as atomic_json
from occ_distill.runtime.paths import ROOT

RUN = ROOT / "runs/current"


def emit(kind, **values):
    RUN.mkdir(parents=True, exist_ok=True)
    record = {"time": time.time(), "kind": kind, **values}

    with (RUN / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")

    tracking.log(record)
    print(json.dumps(record), flush=True)

    return record


def status(stage, **values):
    record = emit("status", stage=stage, **values)
    atomic_json(RUN / "status.json", record)
