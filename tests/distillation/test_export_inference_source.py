"""Check isolated CLI imports, immutability and symlink protection without a cluster."""

import os
import sys
import json
import shutil
import subprocess
import importlib.util
from pathlib import Path

import pytest

root = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "build_driver", root / "scripts/distillation/export_inference_source.py"
)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def snapshot(tmp_path):
    base = tmp_path / "checkout"
    for src in [root / driver.ENTRY, *list((root / "src").rglob("*.py"))]:
        p = base / src.relative_to(root)
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, p)
    index = {p.relative_to(base).as_posix(): driver.sha(p.read_bytes()) for p in base.rglob("*.py")}
    (base / "source-manifest.json").write_text(json.dumps(index), encoding="utf-8")
    return base, index


def test_isolated_help(tmp_path):
    base, index = snapshot(tmp_path)
    dest = tmp_path / "kit"
    report = driver.export(base, dest)
    assert report == json.loads((dest / "driver.json").read_text(encoding="utf-8"))
    data = report["files"]
    assert {k: index[k] for k in data} == data
    assert len(data) < len(index)
    assert "src/occ/models/gated_delta.py" in data
    assert "src/occ_distill/evaluation/prefix_kernel.py" in data
    assert all(v.endswith(".py") for v in data)
    assert not any("/training/" in v for v in data)
    # A CUDA test venv may keep its third-party wheels outside site-packages.
    import safetensors

    wheels = Path(safetensors.__file__).resolve().parents[1]
    assert wheels != root / "src"
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(dest / "src"), str(wheels))),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
    )
    env.pop("COMET_API_KEY", None)
    r = subprocess.run(
        [sys.executable, "-B", str(dest / driver.ENTRY), "--help"],
        cwd=dest,
        env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        capture_output=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr.decode(errors="replace")[-1000:]
    assert b"--manifest-sha256" in r.stdout and b"--output" in r.stdout
    with pytest.raises(ValueError):
        driver.export(base, dest)


def test_changes_and_missing_files_are_rejected(tmp_path):
    base, index = snapshot(tmp_path)
    name = "src/occ/models/gated_delta.py"
    bad = dict(index)
    del bad[name]
    with pytest.raises(ValueError, match="Missing import"):
        driver.collect(base, bad)
    (base / name).write_text("raise RuntimeError('tampering')", encoding="utf-8")
    with pytest.raises(ValueError, match="Changed source"):
        driver.collect(base, index)
    index[name] = driver.sha((base / name).read_bytes())
    for line in (
        "from .module import a",
        "from occ import *",
        'x="/home/"+"other" # PRIVATE KEY-----',
    ):
        (base / name).write_text(line, encoding="utf-8")
        index[name] = driver.sha((base / name).read_bytes())
        with pytest.raises(ValueError):
            driver.collect(base, index)


def test_cli_probe_and_template_are_fixed():
    import re
    import ast
    import hashlib

    runner = (root / "scripts/distillation/run_package_probe.sh").read_text(encoding="utf-8")
    assert runner.count("mv -T SHA256SUMS.partial SHA256SUMS") == 1
    assert runner.count("generate_frozen.py") == 1
    assert 'PYTHONPATH="$root/inference/src"' in runner
    (quoted,) = re.findall(r"--prompt \$('.*?') ", runner)
    prompt = ast.literal_eval(quoted)
    assert (
        hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        == "c90b4752bf79a34756e1e3fb5a1638cc8ee23a088869791882765a99557d1b93"
    )
