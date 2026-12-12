"""CLI exercise without external downloads, real accelerators, or an experiment logger."""

import sys
import json
import hashlib
import importlib.util
from types import SimpleNamespace
from pathlib import Path

import pytest

import torch


@pytest.mark.parametrize("sequence", [(7, 8, 2), (2,), (7, 8, 7)])
def test_example_from_kit(tmp_path, monkeypatch, sequence):
    path = Path("scripts/distillation/generate_frozen.py")
    spec = importlib.util.spec_from_file_location("frozen_script", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    folder = tmp_path / "model"
    folder.mkdir()
    manifest = "3" * 64
    (folder / "READY").write_text(manifest + "\n")
    args = [
        str(path),
        "--folder",
        str(folder),
        "--manifest-sha256",
        manifest,
        "--prompt",
        "Тест",
        "--max-new-tokens",
        str(len(sequence)),
        "--output",
        str(tmp_path / "out.json"),
    ]
    monkeypatch.setattr(sys, "argv", args)
    tokenizer = SimpleNamespace(
        encode=lambda prompt, **kw: SimpleNamespace(ids=[5, 4, 3]),
        decode=lambda ids: "".join(map(str, ids)),
    )
    monkeypatch.setitem(
        sys.modules,
        "tokenizers",
        SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda file: tokenizer)),
    )
    monkeypatch.setattr(m, "load", lambda folder, manifest: (None, {"vocab": {"pad": 0, "eos": 2}}))
    seen = []
    gen = iter(sequence)

    def forward(*args):
        seen.append("forward")
        y = torch.zeros((1, 10))
        y[0, next(gen)] = 1
        return y

    runtime = SimpleNamespace(
        prefill=forward,
        capture=lambda: seen.append("capture"),
        step=forward,
        close=lambda: seen.append("closed"),
    )
    monkeypatch.setattr(m, "runtime", lambda model, meta: runtime)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    m.main()
    value = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert value["text"] == "".join(str(x) for x in sequence if x != 2)
    assert value["input_tokens"] == 3 and value["output_tokens"] == len(sequence) - (2 in sequence)
    assert value["stop_reason"] == ("eos" if 2 in sequence else "limit")
    assert value["prompt_sha256"] == hashlib.sha256("Тест".encode()).hexdigest()
    assert seen.count("closed") == 1 and seen.count("forward") == len(sequence)
    assert seen.count("capture") == int(len(sequence) > 1)
    with pytest.raises(SystemExit):
        m.main()
    with pytest.raises(ValueError):
        m.generate(folder, "4" * 64, "a", 1)
    assert seen.count("closed") == 1
