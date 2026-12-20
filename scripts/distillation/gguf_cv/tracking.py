"""Validated online experiment identity, CPU placement, and append-only receipts."""

import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(2**22), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, obj):
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2).encode()
    with path.open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def monitor(*args):
    script = Path.home() / ".codex/skills/monitor-experiments/scripts/monitor.py"
    r = subprocess.run(
        [sys.executable, "-X", "utf8", str(script), *map(str, args)],
        capture_output=True,
        timeout=90,
    )
    if r.returncode:
        raise RuntimeError(f"Spectr {args[0]} exit {r.returncode}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


def start(root, name, params, *, local=True):
    import comet_ml

    workspace = os.environ["COMET_WORKSPACE"]
    project = os.environ["COMET_PROJECT_NAME"]
    if (
        os.getenv("COMET_MODE") != "online"
        or not os.environ.get("COMET_API_KEY")
        or os.environ.get("COMET_EXPERIMENT_KEY")
        or os.environ.get("COMET_EXISTING_EXPERIMENT_KEY")
        or not re.fullmatch("annenkov_cv_[1-9][0-9]*", name)
    ):
        raise ValueError("check Comet environment and name")
    key = uuid.uuid4().hex
    config = comet_ml.ExperimentConfig(
        name=name,
        log_code=False,
        log_graph=False,
        parse_args=False,
        log_git_metadata=False,
        log_git_patch=False,
        log_env_details=False,
        log_env_gpu=False,
        log_env_host=False,
        log_env_cpu=False,
        log_env_network=False,
        log_env_disk=False,
        auto_output_logging=False,
        auto_param_logging=False,
        auto_metric_logging=False,
        auto_log_co2=False,
        display_summary_level=0,
    )
    exp = comet_ml.start(
        workspace=workspace,
        project_name=project,
        experiment_key=key,
        mode="get_or_create",
        online=True,
        experiment_config=config,
    )
    expected = (
        rf"https://(?:www\.)?comet\.(?:ml|com)/{re.escape(workspace)}/{re.escape(project)}/{key}/?"
    )
    if not re.fullmatch(expected, exp.url) or exp.get_key() != key:
        exp.end()
        raise RuntimeError("wrong online destination")
    exp.set_name(name)
    exp.log_parameters(params)
    node = socket.gethostname()
    write(
        root / "receipt.json",
        dict(
            name=name,
            comet_key=key,
            url=exp.url,
            host=node,
            pid=os.getpid(),
            started=now(),
            session=PROTOCOL["session"],
            params=params,
        ),
    )
    print(name, exp.url, flush=True)
    if not local:
        return exp
    monitor(
        "register",
        name,
        "--session",
        PROTOCOL["session"],
        "--name",
        name,
        "--total-steps",
        params["questions"] if "questions" in params else params["tensors"],
        "--comet-key",
        key,
        "--comet-url",
        exp.url,
    )
    monitor("node-assign", name, node)
    monitor("status", name, "running")
    return exp


def seal(root):
    files = sorted(p for p in root.rglob("*") if p.is_file())
    signatures = {p.relative_to(root).as_posix(): sha(p) for p in files}
    digest = write(root / "SHA256SUMS.json", signatures)
    for k, v in signatures.items():
        if sha(root / k) != v:
            raise RuntimeError("invalid result digest")
    write(root / "COMPLETE", dict(utc=now(), manifest=digest))


def verify(root, *, full=True):
    path = root / "SHA256SUMS.json"
    if json.loads((root / "COMPLETE").read_bytes())["manifest"] != sha(path):
        raise ValueError("invalid receipt")
    for k, v in json.loads(path.read_bytes()).items():
        if root.resolve() not in (root / k).resolve().parents:
            raise ValueError("invalid path")
        if (full or not k.endswith(".npy")) and sha(root / k) != v:
            raise ValueError(f"changed artifact: {k}")
