import json

import pytest
from occ_distill.evaluation.allocator_probe import classify, snapshot, enable_trace

import torch


def test_retention_ignores_free_blocks_other_devices_and_paths():
    active = dict(
        state="active_allocated",
        size=1024,
        address=123456,
        frames=[{"name": "launch_1", "filename": "/private/test.py"}, {"name": "C:/bad/path"}],
    )
    pending = dict(state="active_awaiting_free", size=128)
    state = [
        dict(device=0, blocks=[active, active, pending, dict(state="inactive", size=1024)]),
        dict(device=1, blocks=[active]),
    ]
    first = classify(state, 0)
    assert first["active_bytes"] == 2176
    assert first["total_groups"] == 2
    assert first["largest"][0]["count"] == 2
    assert first["largest"][0]["functions"] == ["launch_1"]
    assert classify(state, 1)["active_bytes"] == 1024
    raw = json.dumps(first)
    assert all(t not in raw for t in ("/private", "C:/", "123456"))


def test_optional_history_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda.memory, "_record_memory_history", None, raising=False)
    assert enable_trace(True) == "unsupported"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA trace")
def test_observe_real_allocator():
    initialized = enable_trace(True)
    try:
        assert initialized == "on"
        x = torch.zeros(1024, 1024, device="cuda", dtype=torch.float32)
        report = snapshot()
        assert report["allocated"] >= x.numel() * 4
        assert report["active_bytes"] >= report["allocated"]
    finally:
        enable_trace(False)
