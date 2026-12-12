"""Opt-in online Comet logging with local artifacts as the source of truth."""

import os
import json

from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.paths import ROOT, CONFIG_ROOT

_experiment = None


def start(stage):
    global _experiment
    required = ("COMET_API_KEY", "COMET_WORKSPACE", "COMET_PROJECT_NAME")
    missing = [key for key in required if not os.environ.get(key)]

    if missing or os.environ.get("COMET_MODE") != "online":
        raise RuntimeError(
            "Online Comet requires COMET_MODE=online, COMET_API_KEY, "
            "COMET_WORKSPACE and COMET_PROJECT_NAME in the process environment."
        )

    import comet_ml

    _experiment = comet_ml.start(
        workspace=os.environ["COMET_WORKSPACE"],
        project_name=os.environ["COMET_PROJECT_NAME"],
        online=True,
    )
    run_name = os.environ.get("OCC_DISTILL_RUN_NAME")
    _experiment.set_name(run_name or f"{ROOT.name}/{stage}")
    if run_name:
        _experiment.log_parameters(
            {
                "stage": stage,
                "artifact_stage": ROOT.name,
                "architecture": os.environ.get("OCC_DISTILL_ARCHITECTURE", ""),
            }
        )

    for name in ("training.json", "evaluation.json", "sources.lock.json"):
        _experiment.log_asset_data(json.loads((CONFIG_ROOT / name).read_text()), name=name)

    stage_record = {"url": _experiment.url, "stage": stage}
    atomic_json(ROOT / "runs" / f"comet-{stage}.json", stage_record)
    if stage == "latency" and os.environ.get("OCC_LATENCY_MODEL") in ("Full", "OCC"):
        model = os.environ["OCC_LATENCY_MODEL"]
        _experiment.log_parameter("latency_model", model)
        atomic_json(ROOT / "runs" / f"comet-latency-{model}.json", stage_record)
    print(f"comet_url={_experiment.url}", flush=True)


def log(record):
    if _experiment is None:
        return

    prefix = record.get("kind", "evaluation")

    if "group" in record:
        prefix += f"/group-{record['group']}"

    metrics = {}

    for key, value in record.items():
        if isinstance(value, (int, float)) and key != "time":
            metrics[f"{prefix}/{key}"] = value
        elif isinstance(value, list) and all(isinstance(item, (int, float)) for item in value):
            metrics.update({f"{prefix}/{key}/{i}": item for i, item in enumerate(value)})

    if metrics:
        _experiment.log_metrics(metrics, step=record.get("step"))


def finish():
    global _experiment

    if _experiment is not None:
        _experiment.end()
        _experiment = None
