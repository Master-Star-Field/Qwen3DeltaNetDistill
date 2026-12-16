from copy import deepcopy

import pytest
from occ_distill.evaluation.loader_probe import trace, memory, compare, tensor_hash

import torch


def test_fingerprint_checks_bytes_shape_dtype_order_and_values():
    x = torch.arange(12, dtype=torch.bfloat16)
    y = torch.arange(20, dtype=torch.int8).reshape(4, 5).T
    v = [("a", x), ("b", y), ("c", torch.tensor(True))]
    assert tensor_hash(v) == tensor_hash(reversed([(n, t.contiguous()) for n, t in v]))
    baseline = tensor_hash(v)
    for replaced in [x.reshape(2, 6), x.to(torch.float32), x.view(torch.int16), x + 1]:
        assert baseline != tensor_hash([("a", replaced), *v[1:]])
    with pytest.raises(ValueError):
        tensor_hash([("m", torch.empty(4, device="meta"))])
    with pytest.raises(ValueError):
        memory(torch.nn.Linear(32, 32))


def test_identical_model_required_before_enabling_compact_load():
    old = dict(
        mode="native",
        before=0,
        after=900,
        peak=1450,
        weight_bytes=859,
        checkpoint="a",
        gpu="test",
        torch="test",
        cuda="test",
        parameters="p",
        buffers="b",
        groups=[1, 2],
        trace=dict(greedy=[[12, 12, 11]] * 24, prompt="x", logits="L"),
    )
    new = dict(deepcopy(old), mode="compact", peak=930)
    assert compare(old, new)["eligible"] and compare(old, new)["peak_saved_bytes"] == 520
    for name in ["parameters", "buffers", "checkpoint", "groups", "gpu", "cuda", "torch"]:
        assert not compare(old, {**new, name: "changed"})["eligible"]
    assert not compare(old, {**new, "peak": 1600})["eligible"]
    assert not compare(old, {**new, "trace": dict(new["trace"], logits="Z")})["eligible"]
    with pytest.raises(ValueError):
        compare(old, dict(new, before=64 * 2**20))
    with pytest.raises(ValueError):
        compare(old, dict(new, trace=dict(greedy=[])))


def test_loader_token_trace_matches_fixed_length_and_seed():
    class Fixture:
        def prefill(self, seq, length, pad):
            assert [len(r) for r in seq] == [127, 251, 513] and length == 24 and pad == 0
            return torch.arange(24).reshape(3, 8).float()

        def capture(self):
            pass

        def step(self, ids):
            assert ids.shape == (3, 1)
            return torch.ones((3, 8)) * ids

    a, b = trace(Fixture()), trace(Fixture())
    assert a == b and a["greedy"] == [[7] * 3] + [[0] * 3] * 23


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
def test_gpu_byte_hash_and_tied_allocation():
    m = torch.nn.Linear(256, 512, bias=False, device="cuda", dtype=torch.bfloat16)
    m.register_buffer("view", m.weight[:128].detach())
    assert memory(m) == 2 * 256 * 512
    assert tensor_hash(m.state_dict().items()) == tensor_hash(
        (k, t.cpu()) for k, t in m.state_dict().items()
    )
