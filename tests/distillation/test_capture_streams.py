from concurrent.futures import ThreadPoolExecutor

import pytest
from occ_distill.evaluation import capture_streams

import torch


def test_reuse_device_and_thread_lifetime(monkeypatch):
    import threading

    device = [0]
    monkeypatch.setattr(capture_streams, "_local", threading.local())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: device[0])
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: object())
    original = capture_streams.capture_stream()
    assert original is capture_streams.capture_stream()
    device[0] = 1
    assert capture_streams.capture_stream() is not original
    device[0] = 0
    assert original is capture_streams.capture_stream()
    with ThreadPoolExecutor(max_workers=1) as pool:
        other = pool.submit(capture_streams.capture_stream).result()
        assert other is not original
        assert other is pool.submit(capture_streams.capture_stream).result()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
def test_capture_reuse_does_not_change_forward_bytes():
    from occ_distill.evaluation.workspace_probe import one

    matrix = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    for batch in (1, 8, 1):
        assert one(batch, matrix, reuse=False) == one(batch, matrix, reuse=True)
