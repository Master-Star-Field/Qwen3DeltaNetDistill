from types import SimpleNamespace

import pytest
from occ_distill.evaluation.kv_prefix import Prefix
from occ_distill.evaluation.prefix_attention import attach, expanded, _attention, partitioned

import torch


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "prompt,padding,cap", [(1, 0, 9), (64, 13, 71), (65, 40, 130), (384, 345, 527), (512, 75, 601)]
)
@torch.inference_mode()
def test_causal_partitioning_matches_reference(prompt, padding, cap, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    generator = torch.Generator(device=device).manual_seed(436)

    def rand(h, t):
        return torch.randn((2, h, t, 128), device=device, generator=generator, dtype=torch.bfloat16)

    q = rand(8, 1)
    left = torch.tensor([padding, 0], device=device)
    prefix = Prefix(2, 2, cap, 128, prompt, 128, device)
    col = torch.arange(cap, device=device)
    active = (col[None, :] >= left[:, None]) & (col[None, :] <= prompt)
    mask = active[:, None, None, :]
    layer = SimpleNamespace(training=False, num_key_value_groups=4)
    attach(layer, prefix, "reference")
    for start in range(0, prompt, 128):
        t = min(prompt - start, 128)
        k, v = prefix.prefill(rand(2, t), rand(2, t), start, left)
        assert k.shape[-2] == start + t
    live = prefix.append(rand(2, 1), rand(2, 1), torch.tensor([prompt], device=device))
    slow = expanded(q, prefix, mask)
    assert torch.isfinite(slow).all()
    result, _ = _attention(layer, q, *live, mask)
    assert torch.equal(result.transpose(1, 2), slow)
    if prefix.end:
        with pytest.raises(RuntimeError, match="bound"):
            _attention(layer, q, live[0].clone(), live[1], mask)
    for part in (64, 128, 256):
        out = partitioned(q, prefix, mask, part=part)
        torch.testing.assert_close(out, slow, atol=0.008, rtol=0.01)
    out = partitioned(q, prefix, torch.zeros_like(mask))
    assert not out.count_nonzero()
    with pytest.raises(ValueError):
        partitioned(q, prefix, mask[:, :, :, :-1])
    with pytest.raises(ValueError):
        partitioned(q, prefix, mask, part=20)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
@torch.inference_mode()
def test_prefix_state_graph_and_accounting(monkeypatch):
    import sys
    import types
    import importlib

    pytest.importorskip("transformers")
    provider = types.ModuleType("fla.ops.gated_delta_rule")

    def unused(*args, **kwargs):
        raise AssertionError("This is an isolated attention test")

    provider.chunk_gated_delta_rule = provider.fused_recurrent_gated_delta_rule = unused
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    names = [
        "occ_distill.models.blocks",
        "occ_distill.models.inference",
        "occ_distill.evaluation.engine",
        "occ_distill.evaluation.prefix_engine",
    ]
    originals = {k: sys.modules.pop(k, None) for k in names}
    try:
        cls = importlib.import_module(names[-1]).PrefixState
        layer = SimpleNamespace(
            config=SimpleNamespace(num_key_value_heads=2),
            head_dim=128,
            layer_idx=3,
            num_key_value_groups=4,
            training=False,
        )
        model = SimpleNamespace(
            layers=[SimpleNamespace(block_type="full_attention", self_attn=layer)]
        )
        state = cls(model, 2, 384, 287, 128, "reference")
        metrics = state.memory(287)
        assert metrics["kv_reserved_bytes"] == state.memory(384)["kv_used_bytes"]
        assert metrics["kv_prefix_tokens"] == 256
        assert metrics["kv_used_bytes"] == 4 * 128 * (256 * 2 * 33 // 32 + 31 * 4)
        torch.manual_seed(426)

        def x(h, t):
            return torch.randn(2, h, t, 128, device="cuda", dtype=torch.bfloat16)

        state.reset(torch.tensor([0, 72], device="cuda"))
        for offset, t in [(0, 128), (128, 128), (256, 31)]:
            state.offset = offset
            state.update(x(2, t), x(2, t), 3)
        state.decode = True
        q, k, v = x(8, 1), x(2, 1), x(2, 1)

        def replay():
            valid = (state.keys <= state.column) & (state.keys >= state.left[:, None])
            return _attention(layer, q, *state.update(k, v, 3), valid[:, None, None, :])[0]

        state.column.fill_(287)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                replay()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = replay()
        for j in [287, 288, 289]:
            state.column.fill_(j)
            v.normal_()
            graph.replay()
            gold = replay()
            assert torch.equal(result, gold)
            assert torch.equal(state.layers[3].tail[1][:, :, j - 256 : j - 255], v)
        graph.reset()
    finally:
        for name, value in originals.items():
            sys.modules.pop(name, None)
            if value is not None:
                sys.modules[name] = value
