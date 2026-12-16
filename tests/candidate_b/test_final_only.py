"""Offline checks for the final-export-only variant of the training loop."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from occ_distill.candidate_b import train, worker
from occ_distill.candidate_b.model import budget
from occ_distill.candidate_b.packing import save_tensors
from occ_distill.candidate_b.protocol import config


def test_final_profile(tmp_path):
    profile = tmp_path / "profile.json"
    c = dict(config(), checkpoint_interval=0, min_free_GiB=16)
    profile.write_text(json.dumps(c))
    assert config(profile) == c
    assert worker.disk_threshold(tmp_path, c, "execute") == 16
    assert worker.disk_threshold(tmp_path, config(), "resume") == 48
    with pytest.raises(RuntimeError, match="no final export"):
        worker.disk_threshold(tmp_path, c, "resume")
    (tmp_path / "exports").mkdir()
    (tmp_path / "exports/student.json").write_text("{}")
    assert worker.disk_threshold(tmp_path, c, "resume") == 4
    sizes = budget()
    assert sizes["bf16"] + sizes["packed"] - sizes["router"] == 7_798_289_896
    for bad in (-1, False, 1.5, "0"):
        profile.write_text(json.dumps(dict(c, checkpoint_interval=bad)))
        with pytest.raises(ValueError, match="checkpoint_interval"):
            config(profile)


@pytest.mark.parametrize("variant", ["complete", "interrupted", "bad-count", "rolling"])
def test_optimizer_state_never_written_in_final_only_mode(tmp_path, monkeypatch, variant):
    (tmp_path / "runs").mkdir()
    rolling = variant == "rolling"
    c = dict(
        config(),
        checkpoint_interval=2 if rolling else 0,
        steps=4,
        log_interval=1,
        validation_steps=[],
    )
    rows = [dict(step=i, domain="test", rows=[dict(n=1)]) for i in range(1, 5)]
    corpus = SimpleNamespace(
        units={"train": rows},
        meta={"partitions": {"train": {"tokens": 5 if variant == "bad-count" else 4}}},
    )
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.AdamW(model.parameters())
    calls, exports, checkpoints = [], [], []

    def make_store(*args):
        assert rolling, "unexpected checkpoint access"
        return SimpleNamespace(
            current=lambda: None, save=lambda m, o, step, n: checkpoints.append(step)
        )

    def step(teacher, student, optimizer, dataset, unit, profile, route):
        if variant == "interrupted" and unit["step"] == 3:
            raise RuntimeError("test interruption")
        optimizer.zero_grad(set_to_none=True)
        student(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        calls.append(unit["step"])
        return dict(loss=1.0, visits=24)

    def export(student, path, *, packed):
        assert calls == [1, 2, 3, 4]
        assert all(p.grad is None for p in student.parameters())
        exports.append((path.name, packed))
        state = student.state_dict()
        return save_tensors(state, path, sum(x.numel() * x.element_size() for x in state.values()))

    monkeypatch.setattr(train, "Checkpoint", make_store)
    monkeypatch.setattr(train, "route_plan", lambda cfg: [()] * 4)
    monkeypatch.setattr(train, "initialize", lambda *args: model)
    monkeypatch.setattr(train, "optimizer", lambda *args: opt)
    monkeypatch.setattr(train, "update", step)
    monkeypatch.setattr(train, "check_space", lambda *args: None)
    monkeypatch.setattr(train, "export", export)
    monkeypatch.setattr(train, "restore", lambda student, *args, **kw: student)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch, "save", Mock(side_effect=AssertionError("unexpected pickle")))
    args = (tmp_path, c, None, corpus, "test-identity", Mock())
    if variant in ("interrupted", "bad-count"):
        with pytest.raises(RuntimeError, match="test interruption|not all examples"):
            train.prepare_export(*args)
        assert not list((tmp_path / "exports").iterdir())
        assert not exports
    else:
        train.prepare_export(*args)
        assert exports == [("bf16.safetensors", False), ("packed.safetensors", True)]
        assert (tmp_path / "exports/student.json").is_file()
        assert len((tmp_path / "runs/steps.jsonl").read_text().splitlines()) == 4
    assert checkpoints == ([2, 4] if rolling else [])
    assert not list(tmp_path.rglob("*.pt"))
