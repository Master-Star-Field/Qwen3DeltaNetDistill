"""No model download, real weights, training steps or GPU execution."""

from types import SimpleNamespace

import pytest
import torch

from occ_distill.candidate_b.inference import Requests, Visit, common_prefix, layers
from occ_distill.candidate_b.model import (
    StepProjection,
    Student,
    budget,
    route_tuple,
    weighted_factors,
)
from occ_distill.candidate_b.packing import bits, decode, encode, layout
from occ_distill.candidate_b.protocol import MASKS, config
from occ_distill.candidate_b.routing import Router


def test_meta_full_text_layout():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    cfg = Qwen3_5TextConfig(
        vocab_size=248320,
        hidden_size=2560,
        intermediate_size=9216,
        num_attention_heads=16,
        num_key_value_heads=4,
        num_hidden_layers=32,
        head_dim=256,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=True,
        full_attention_interval=4,
        attn_output_gate=True,
        attention_bias=False,
    )
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        t = Qwen3_5TextModel(cfg)
        s = Student(t, None)
        assert len(s.attention) == len(s.cells) == 8
        assert set(s.bridge) == set("23456")
        assert sum(x.numel() for x in t.parameters()) == 4205751296
        assert sum(x.numel() for x in s.parameters()) == 2583577818
        assert all(p.requires_grad for p in s.parameters())
        assert set(s.parts()) == set(config()["optimizer"]["peak_lr"])
        assert len(set(map(id, s.parameters()))) == sum(len(v) for v in s.parts().values())
        assert budget()["router"] == 2 * sum(p.numel() for p in Router().parameters())
        assert sum(layout(s).values()) + budget()["router"] == 2631134260
        grid = [list(config()["ranks"]) for _ in range(8)]
        for a, b in ((0, 7), (2, 6)):
            grid[a] = [v - 32 for v in grid[a]]
            grid[b] = [v + 32 for v in grid[b]]
        varied = Student(t, None, ranks=grid)
        assert layout(varied) == layout(s)
        assert varied.cells[0].projections["out_proj"].right[0].shape[0] == 224
        assert varied.cells[7].projections["out_proj"].left[1].shape[1] == 288
        assert varied.cells[2].projections["in_proj_z"].skip_bias.numel() == 1
        assert varied.cells[6].projections["in_proj_z"].skip_bias.numel() == 3
        assert budget()["packed"] < config()["packed_limit"]
        assert budget()["bf16"] == 5168483380
        for m in MASKS:
            sequence = layers(s, m)
            assert len(sequence) == 32 - len(m)
            assert [x.linear_attn.layer_idx for x in sequence if isinstance(x, Visit)] == [
                4 * g + d for g in range(8) for d in range(3) if g not in m or d != 1
            ]


def test_weighted_initialization_is_exact_at_rank_and_has_neutral_gates():
    torch.manual_seed(87)
    w = torch.randn(32, 32)
    weights = [w, torch.randn_like(w), torch.randn_like(w)]
    scale = torch.linspace(0.1, 2, 32)
    x = torch.randn(2, 4, 32)
    p = StepProjection(weights, [scale] * 3, 32, 17, allow_skip=True)
    for d in (0, 1, 2):
        y = p(x, depth=d)
        torch.testing.assert_close(y, x @ weights[d].T, atol=0.0001, rtol=0.0001)
    with torch.no_grad():
        p.skip_bias.fill_(1)
    assert not torch.equal(p(x, depth=2), p(x, depth=2, skipped=True))
    with pytest.raises(ValueError):
        p(x, depth=1, skipped=True)
    loss = (p(x, depth=2, skipped=True) + p(x, depth=1)).square().mean()
    loss.backward()
    assert all(v.grad is not None and v.grad.abs().sum() > 0 for v in p.parameters())
    a, b = weighted_factors(w, scale, 8, 9)
    aa, bb = weighted_factors(w, scale, 8, 9)
    torch.testing.assert_close(a @ b, aa @ bb)
    with pytest.raises(ValueError):
        weighted_factors(w, torch.zeros(32), 9, 0)


@pytest.mark.parametrize("depth", [6, 8, 16])
def test_archive_roundtrip(depth):
    w = torch.randn(37, 128).bfloat16()
    w[0] = 0
    q, s = encode(w, depth)
    out = decode(q, s, depth)
    assert out.dtype == w.dtype and out.shape == w.shape and not out[0].any()
    assert (out.float() - w.float()).square().mean() < 0.002
    if depth != 16:
        assert s.shape == (37, 2)
        assert q.nbytes + s.nbytes == w.numel() * (depth * 8 + 2) // 64
    else:
        assert torch.equal(w, out)
    assert bits("cells.4.projections.out_proj.left.0") == 16
    assert bits("cells.4.projections.out_proj.weight") == 8
    assert bits("attention.2.mlp.gate_proj.weight") == 6
    assert bits("attention.2.self_attn.k_norm.weight") == 16


@pytest.mark.parametrize("skip", [True, False])
def test_static_visit_matches_training_order(skip):
    def visit(h, d, cache, valid, skipped, scan):
        assert skipped == (d == 2 and skip)
        assert d not in cache.executed
        cache.executed.add(d)
        return h + (d + 1) ** 2, None

    cell = SimpleNamespace(first=12, geometry={}, mix=torch.tensor([0.25, -0.3]), visit=visit)
    cache = SimpleNamespace(executed=set())

    def bridge(h, e):
        return h * 0.5 + e

    x = torch.randn(3, 5, 7)
    result = x
    for d in (0, 2) if skip else (0, 1, 2):
        view = Visit(cell, d, bridge if skip and d == 2 else None)
        result = view.apply(result, cache, None, None)
    y = torch.lerp(x + 1, x, cell.mix[0].tanh())
    y = bridge(y, x) if skip else y + 4
    expected = torch.lerp(y, x, cell.mix[1].tanh()) + 9
    torch.testing.assert_close(result, expected)
    assert cache.entry is None


def test_prompt_grouping_and_route_lock():
    assert common_prefix([[1, 2, 3], [1, 2, 4]]) == [1, 2]
    assert common_prefix([[1], [2]]) == []
    for bad in ((1,), (7,), (2, 3, 4, 5), (6, 4), (2, 2)):
        with pytest.raises(ValueError):
            route_tuple(bad)
    s = Requests(None, None, None, dict(max_skips=3))
    assert s.decide([9]) == ()
    s.decide = lambda p: (2,) if p[0] % 2 else ()
    s.bind = lambda m: SimpleNamespace(
        generate=lambda prompts, *args: [[*q, len(m)] for q in prompts]
    )
    assert s.generate([[1], [2], [5], [4]], 2, 0, {1}) == [[1, 1], [2, 0], [5, 1], [4, 0]]
