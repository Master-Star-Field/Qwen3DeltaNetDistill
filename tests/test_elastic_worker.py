"""Offline checks for the elastic worker, including a previously failed first attempt."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from occ_distill.training.elastic_suite import output_name

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/distillation/run_elastic_suite.sh"


def executable(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("#!/usr/bin/env bash\nset -eu\n" + body + "\n").encode())
    path.chmod(0o755)


@pytest.fixture
def project(tmp_path):
    if sys.platform == "win32":
        bash = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
        if not bash.is_file():
            pytest.skip("Git Bash is required for the Windows runner smoke test")
    else:
        bash = shutil.which("bash")
        if not bash:
            pytest.skip("Bash is not installed")
    work = tmp_path / "project"
    allowed = work / "retry"
    checkout = allowed / "checkout"
    cfg_dir = checkout / "configs/distillation"
    cfg_dir.mkdir(parents=True)
    info = json.loads((REPO / "configs/distillation/elastic_96.json").read_bytes())
    cfg = cfg_dir / "elastic_96.json"
    cfg.write_text(json.dumps(info))
    snapshot = (
        work
        / "artifacts/tri6_lag/hf/hub/models--occ-ai--OCC-4B/snapshots"
        / info["teacher_revision"]
    )
    snapshot.mkdir(parents=True)
    for filename in ("config.json", "model.safetensors.index.json"):
        (snapshot / filename).write_text("{}")
    series = allowed / "artifacts"
    inputs = series / "tri6_lag"
    (inputs / "runs").mkdir(parents=True)
    (inputs / "data/evaluation").mkdir(parents=True)
    (inputs / "data/evaluation/file").write_text("evaluation")
    (inputs / "data/test.jsonl").write_text("test")
    (inputs / "tinyBenchmarks.pkl").write_text("tiny")
    corpus = series / "loop-guarded-b977816a512d"
    corpus.mkdir()
    for file in ("train.jsonl", "validation.jsonl", "manifest.json"):
        (corpus / file).write_text(file)
    original = series / output_name(96)
    original.mkdir()
    (original / "untouched.log").write_text("failed before training")
    executable(
        inputs / "venv/bin/python",
        r"""if [[ "$1" == "-I" ]]; then exec "$TEST_PYTHON" "$@"; fi
[[ "$*" == "-m occ_distill.training.elastic_suite --profile "*' --attempt 2' ]]
cd "$OCC_DISTILL_WORKDIR"
[[ "$(cat data/evaluation/file)" == evaluation ]]
[[ "$(cat data/test.jsonl)" == test ]]
[[ "$(cat tinyBenchmarks.pkl)" == tiny ]]
[[ "$(cat data/train.jsonl)" == train.jsonl ]]
[[ "$(cat runs/model-path.txt)" == "$SNAPSHOT" ]]
mkdir checkpoints/dummy
echo ok > checkpoints/dummy/READY
echo '{}' > runs/probe-results.json""",
    )
    executable(checkout / "bin/df", "echo 80000000000")
    executable(checkout / "bin/nvidia-smi", "echo local-fixture")
    runner = checkout / "runner.sh"
    runner.write_bytes(SCRIPT.read_bytes().replace(b"\r\n", b"\n"))

    def invoke(*args, bad_path=False, bad_revision=False):
        if bad_revision:
            cfg.write_text(json.dumps({**info, "teacher_revision": "0" * 40}))
        # No cr, network, model loader, real Comet credentials or GPU are involved.
        cmd = r"""
set -eu
export PATH="$PWD/bin:$PATH"
export OCC_ALLOWED_ROOT="$(cd .. && pwd -P)"
export OCC_DISTILL_WORKDIR="$OCC_ALLOWED_ROOT/artifacts"
export OCC_DISTILL_RUN_NAME=annekov_sid_noise_test_96
export SNAPSHOT="$(cd ../../artifacts/tri6_lag/hf/hub/models--occ-ai--OCC-4B/snapshots/* && pwd -P)"
if [[ "$BAD_PATH" == 1 ]]; then SNAPSHOT="$OCC_ALLOWED_ROOT"; fi
printf '%s\n' "$SNAPSHOT" > "$OCC_DISTILL_WORKDIR/tri6_lag/runs/model-path.txt"
if [[ "$*" != *"--check-inputs"* ]]; then
  export COMET_MODE=online COMET_API_KEY=fixture COMET_PROJECT_NAME=distill COMET_WORKSPACE=fixture
fi
exec bash runner.sh 96 "$@"
"""
        env = {k: v for k, v in os.environ.items() if not k.startswith("COMET_")}
        env.update(TEST_PYTHON=Path(sys.executable).as_posix(), BAD_PATH=str(int(bad_path)))
        return subprocess.run(
            [str(bash), "-c", cmd, "local", *args],
            cwd=checkout,
            env=env,
            text=True,
            capture_output=True,
            timeout=45,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    return invoke, series


def test_retry_dry_run_does_not_create_output(project):
    invoke, series = project
    status = invoke("--retry", "--check-inputs")
    assert status.returncode == 0, status.stderr
    assert output_name(96, 2) in status.stdout
    assert not (series / output_name(96, 2)).exists()
    assert invoke("--check-inputs").returncode != 0


@pytest.mark.parametrize("options", [{"bad_path": True}, {"bad_revision": True}])
def test_unapproved_snapshot_does_not_start(project, options):
    invoke, series = project
    status = invoke("--retry", "--check-inputs", **options)
    assert status.returncode == 2 and "pinned teacher revision" in status.stderr, status.stderr
    assert not (series / output_name(96, 2)).exists()


def test_original_preserved_and_second_attempt_single_use(project):
    invoke, series = project
    second = series / output_name(96, 2)
    status = invoke("--retry")
    assert status.returncode == 0, (status.stdout, status.stderr)
    assert (second / "SHA256SUMS").is_file()
    old = series / output_name(96)
    assert (old / "untouched.log").read_text() == "failed before training"
    assert not (old / "SHA256SUMS").exists()
    assert invoke("--retry").returncode == 2
