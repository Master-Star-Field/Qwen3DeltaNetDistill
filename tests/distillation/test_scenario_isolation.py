from types import SimpleNamespace

import pytest

import torch


def test_peak_is_reset_only_after_larger_previous_batch_is_released(monkeypatch):
    from occ_distill.evaluation.latency import measure

    alloc = {"live": 9000, "peak": 9000}
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: alloc["live"])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: alloc["peak"])
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: alloc["peak"])
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda: alloc.update(peak=alloc["live"])
    )

    def use(n):
        alloc["live"] = n
        alloc["peak"] = max(n, alloc["peak"])

    class Engine:
        graph = shape = state = object()

        def release_batch(self):
            self.state = self.graph = self.shape = None
            use(100)

        def prefill(self, prompts, count, pad):
            self.state = SimpleNamespace(memory=lambda _: {})
            use(120)
            return torch.zeros(1, 2)

        def capture(self):
            self.graph = object()
            use(140)

        def step(self, token):
            use(150)
            return torch.zeros(1, 2)

    engine = Engine()
    tokenizer = SimpleNamespace(pad_token_id=0)
    row = measure(engine, [[1, 2]], tokenizer, 4, 1)
    assert row["live_before_release_bytes"] == 9000
    assert row["live_before_prefill_bytes"] == 100
    assert row["scenario_peak_allocated_bytes"] == 150
    assert row["graph_already_captured"] is False
    engine.release_batch = lambda: None
    with pytest.raises(RuntimeError, match="still live"):
        measure(engine, [[1, 2]], tokenizer, 4, 1)
