"""Verify cache routing and cleanup in the small inference loader without FLA."""

import sys
import importlib.util
from types import SimpleNamespace
from pathlib import Path

import pytest
from occ_distill.evaluation import kv_layout, package_io, unseen_final, prefix_attention

import torch


@pytest.mark.parametrize("cache", ["native", "grouped", "prefix", "prefix_arena", "batched"])
def test_loader_routes_and_releases_when_forward_raises(cache, monkeypatch):
    class State:
        pass

    class Engine:
        def __init__(self, root, **kw):
            self.opts = kw
            self.state = None
            self.prefill_tokens = 256

        def prefill(self, prompts, max_new, pad_id, chunk=None):
            assert self._request == (512, 256)
            assert chunk == 256
            state = driver.PrefixState.__new__(driver.PrefixState)
            state.arena = driver.PrefixArena() if self.fixed_workspace else None
            self.state = state
            if state.arena is not None:
                key = torch.ones(1, 1, 256, 64, dtype=torch.bfloat16)
                pair = state.arena.history(key, key, 512, 512)
                assert len(pair) == 2 and state.arena.live > 0
            if max_new == 65:
                raise RuntimeError("interrupted prefill")
            return 7

    monkeypatch.setitem(
        sys.modules,
        "occ_distill.evaluation.engine",
        SimpleNamespace(Engine=Engine, InferenceState=State),
    )
    path = Path(package_io.__file__).with_name("prefix_engine.py")
    spec = importlib.util.spec_from_file_location("prefix_arena_bridge", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    monkeypatch.setitem(sys.modules, "occ_distill.evaluation.prefix_engine", driver)
    calls = []
    monkeypatch.setattr(prefix_attention, "install", lambda m: calls.append("prefix"))
    monkeypatch.setattr(
        kv_layout,
        "install",
        lambda m, batched=False: calls.append("batched" if batched else "grouped"),
    )
    monkeypatch.setattr(package_io, "tensors", lambda m: {"buffer": SimpleNamespace(is_cuda=True)})
    monkeypatch.setattr(package_io, "validate_meta", lambda meta: None)
    model = SimpleNamespace(training=False)
    direct = package_io.runtime(model, dict(cache=cache, prefill=256))
    assert direct.model is model
    assert direct.prefill_tokens == 256
    assert direct.cache_quantum == (2048 if cache in ("native", "batched") else 128)
    assert direct.prefill_layout == (cache if cache in ("grouped", "batched") else "standard")
    assert direct.state is direct.graph is direct.shape is None
    if not cache.startswith("prefix"):
        assert type(direct) is Engine
        assert calls == ([cache] if cache in ("grouped", "batched") else [])
        before = unseen_final.packed_engine({"selection": {"cache": cache}}, "root", "folder")
        assert direct.prefill_layout == before.opts.get("prefill_layout", "standard")
        assert direct.cache_quantum == before.opts.get("cache_quantum", 2048)
        return
    assert calls == ["prefix"]
    monkeypatch.setattr(
        driver.PrefixEngine, "__init__", lambda obj, root, **kw: setattr(obj, "opts", kw)
    )
    before = unseen_final.packed_engine({"selection": {"cache": cache}}, "root", "folder")
    assert direct.backend == before.opts["backend"] == "fused"
    assert direct.fixed_workspace == before.opts["fixed_workspace"] == (cache == "prefix_arena")
    assert direct.prefill([list(range(512))], 64, 0) == 7
    assert direct._request is None
    if direct.fixed_workspace:
        assert direct.state.arena.live == 0 and direct.state.arena.peak == 131072
    with pytest.raises(RuntimeError, match="interrupted prefill"):
        direct.prefill([list(range(512))], 65, 0)
    assert direct._request is None
    if direct.fixed_workspace:
        assert direct.state.arena.live == 0 and direct.state.arena.peak == 131072
