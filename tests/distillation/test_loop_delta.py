from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from occ_distill.models.loop_delta import (  # noqa: E402
    PROJECTIONS,
    ARCHITECTURE,
    LoopLinear,
    LoopDeltaDecoder,
    make_groups,
    load_meta_groups,
    reference_expand,
)

from torch import nn  # noqa: E402


def source(depth, device="cpu"):
    def dense(a=32, b=32):
        return nn.Linear(a, b, bias=False, device=device)

    block = nn.Module()
    block.input_layernorm = nn.LayerNorm(32, device=device)
    block.post_attention_layernorm = nn.LayerNorm(32, device=device)
    block.block_type = "linear_attention"
    block.mlp = nn.Module()
    block.mlp.gate_proj = dense(32, 64)
    block.mlp.up_proj = dense(32, 64)
    block.mlp.down_proj = dense(64, 32)
    attn = block.linear_attn = nn.Module()
    attn.in_proj_qkv = dense(32, 96)
    attn.in_proj_z = dense()
    attn.out_proj = dense()
    attn.in_proj_a = dense(32, 2)
    attn.in_proj_b = dense(32, 2)
    attn.norm = nn.LayerNorm(16, device=device)
    attn.conv1d = nn.Conv1d(96, 96, 4, groups=96, bias=False, device=device)
    attn.A_log = nn.Parameter(torch.ones(2, device=device))
    attn.dt_bias = nn.Parameter(torch.zeros(2, device=device))
    attn.layer_idx = depth
    attn.key_dim = attn.value_dim = 32
    attn.num_k_heads = attn.num_v_heads = 2
    attn.head_k_dim = attn.head_v_dim = 16
    attn.conv_dim = 96
    attn.conv_kernel_size = 4
    return block.requires_grad_(False)


def scan(view, x, cache, attention_mask):
    del attention_mask
    key = view.layer_idx
    u, v, w = view.in_proj_qkv(x).chunk(3, -1)
    old = cache.get(key, torch.zeros_like(u[:, :1]))
    sequence = (u * v + w).cumsum(1) + old
    cache[key] = sequence[:, -1:]
    return view.out_proj(view.in_proj_z(x).sigmoid() * sequence)


def test_shared_policy_updates_only_the_selected_projection_bases():
    from occ_distill.training.policy_probe import choose_params

    torch.manual_seed(607)

    class Fixture(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList()
            for idx in (12, 16, 24, 28):
                refs = [source(idx + i) for i in range(3)]
                self.layers.append(LoopDeltaDecoder(refs[0], 32, originals=refs))

    model = Fixture().requires_grad_(False)
    opt_cfg = dict(variant="loop_delta", active_groups=[3, 4, 6, 7], update_groups=[6, 7])
    chosen = choose_params(model, opt_cfg)
    assert set(chosen) == {
        f"{g}.0.projections.{name}.weight" for g in (6, 7) for name in ("out_proj", "down_proj")
    }
    for p in chosen.values():
        p.requires_grad_(True)
    tensors = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.SGD(chosen.values(), lr=1.0e-3)
    x = torch.randn(1, 3, 32)
    for cell in model.layers:
        x = cell.loop(x, {}, None, scan)
    x.square().mean().backward()
    assert all(
        p.grad is not None and 0 < p.grad.norm().item() < float("inf") for p in chosen.values()
    )
    optimizer.step()
    changed = {k for k, v in model.state_dict().items() if not torch.equal(tensors[k], v)}
    assert changed == {
        f"layers.{i}.projections.{name}.weight"
        for i in (2, 3)
        for name in ("out_proj", "down_proj")
    }
    with pytest.raises(ValueError):
        choose_params(model, {**opt_cfg, "update_groups": [2, 6]})
    model.layers[0].set_schedule([0, 2])
    with pytest.raises(ValueError, match="depth"):
        choose_params(model, opt_cfg)


def test_offset_codec_has_a_single_shared_gradient_and_hard_sharing():
    torch.manual_seed(7)
    linears = [nn.Linear(32, 64, bias=False) for _ in range(3)]
    layer = LoopLinear(linears[0], 32, trainable=True)
    layer.initialize([x.weight for x in linears], 1)
    assert list(layer.parameters()) == [layer.weight]
    assert layer.codes.dtype == torch.int8
    assert (layer.codes.eq(0).all(0).sum(1) >= 1).all()
    loss = sum((i + 1) * layer.effective(i).sum() for i in range(3))
    loss.backward()
    torch.testing.assert_close(layer.weight.grad, torch.full_like(layer.weight, 6))
    for i, original in enumerate(linears):
        assert (layer.effective(i) - original.weight).square().mean().sqrt().item() < 0.012
    assert not any(x.weight.grad is not None for x in linears)


def test_codec_handles_zeros_and_rejects_malformed_width():
    base = nn.Linear(32, 16, bias=False)
    layer = LoopLinear(base, 16, trainable=False)
    layer.initialize([base.weight] * 3, 0)
    for i in range(3):
        torch.testing.assert_close(layer.effective(i), base.weight)
    with pytest.raises(ValueError):
        layer.effective(3)
    with pytest.raises(ValueError):
        LoopLinear(nn.Linear(17, 16, bias=False), 16, trainable=False)


def test_loop_is_chunk_equivalent_and_keeps_separate_histories():
    torch.manual_seed(112)
    originals = [source(i) for i in range(4, 7)]
    cell = LoopDeltaDecoder(originals[0], 32, originals=originals)
    x = torch.randn(2, 9, 32)
    full_state, chunk_state = {}, {}
    full = cell.loop(x, full_state, None, scan)
    pieces = [cell.loop(part, chunk_state, None, scan) for part in x.split(3, dim=1)]
    torch.testing.assert_close(torch.cat(pieces, 1), full, atol=2e-6, rtol=2e-5)
    assert set(full_state) == set(chunk_state) == {4, 5, 6}
    full.square().mean().backward()
    assert all(p.grad is None for b in originals for p in b.parameters())
    assert len([p for p in cell.parameters() if p.requires_grad]) == len(PROJECTIONS) + 1
    assert all(
        layer.weight.grad.isfinite().all() and layer.weight.grad.abs().sum() > 0
        for layer in cell.projections.values()
    )
    assert cell.input_mix.grad.abs().sum() > 0
    assert all(p.grad is None for p in cell.gates.parameters())
    cell.set_schedule((0, 2))
    reduced, history = cell.allocate_state(2, "cpu", torch.bfloat16)
    assert set(reduced) == set(history) == {4, 6}
    assert reduced[4].dtype == torch.float32 and history[4].dtype == torch.bfloat16
    assert reduced[4].data_ptr() != reduced[6].data_ptr()
    with pytest.raises(ValueError):
        cell.set_schedule((0,))


def test_loading_does_not_read_skipped_teacher_weights_or_retain_decoder():
    layers = nn.ModuleList(source(i) for i in range(32))
    teacher = SimpleNamespace(layers=layers)
    selection = {
        "architecture": ARCHITECTURE,
        "active_groups": [3, 4, 6, 7],
        "group_size": 32,
        "hard_shared": 1,
    }
    groups = make_groups(teacher, selection, initialize=True)
    weights = groups.state_dict()
    assert sum(map(len, groups)) == 4
    for g in selection["active_groups"]:
        for i in (1, 2):
            teacher.layers[4 * g + i] = nn.Identity()
    restored = make_groups(teacher, selection, initialize=False)
    restored.load_state_dict(weights, strict=True)
    x = torch.randn(1, 4, 32)
    for g in selection["active_groups"]:
        a = restored[g][0].loop(x, {}, None, scan)
        b = groups[g][0].loop(x, {}, None, scan)
        torch.testing.assert_close(a, b)
    assert not any(p.requires_grad for p in restored.parameters())
    assert not set(map(id, restored.modules())) & set(map(id, layers.modules()))


@pytest.mark.parametrize("active", [[3, 4, 6, 7], list(range(8)), [7]])
def test_meta_shapes_never_retain_original_or_alias_parent(active):
    teacher = SimpleNamespace(
        layers=nn.ModuleList(source(i) for i in range(32)), embed_tokens=nn.Embedding(2, 32)
    )
    plan = dict(
        architecture=ARCHITECTURE,
        active_groups=active,
        group_size=32,
        hard_shared=1,
        schedules={"7": [0, 2]},
    )
    reference = make_groups(teacher, plan, initialize=True)
    weights = reference.state_dict()
    with pytest.raises(ValueError, match="empty templates"):
        load_meta_groups(teacher, plan, weights)
    for i in active:
        for offset in range(3):
            teacher.layers[4 * i + offset] = source(4 * i + offset, device="meta")
    restored = load_meta_groups(teacher, plan, weights)
    for key, v in restored.state_dict().items():
        assert torch.equal(v, weights[key]) and v.data_ptr() != weights[key].data_ptr()
    assert not restored.training and not any(p.requires_grad for p in restored.parameters())
    for i in active:
        layer = restored[i][0]
        assert layer.layer_idx == 4 * i and layer.schedule == reference[i][0].schedule
        x = torch.randn(1, 4, 32)
        assert torch.equal(layer.loop(x, {}, None, scan), reference[i][0].loop(x, {}, None, scan))
    key = next(k for k in weights if k.endswith(".codes"))
    with pytest.raises(ValueError, match="Bad checkpoint"):
        load_meta_groups(teacher, plan, {**weights, key: weights[key].float()})
    with pytest.raises(ValueError, match="Bad checkpoint"):
        load_meta_groups(teacher, plan, {**weights, key: weights[key][:1]})
    with pytest.raises(ValueError, match="keys"):
        load_meta_groups(teacher, plan, {k: x for k, x in weights.items() if k != key})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_bf16_gpu_reference_projection_and_ste():
    torch.manual_seed(89)
    linears = [
        nn.Linear(256, 512, bias=False, device="cuda", dtype=torch.bfloat16) for _ in range(3)
    ]
    layer = LoopLinear(linears[0], 64, trainable=True)
    layer.initialize([x.weight for x in linears], 1)
    layer.fused = False
    x = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
    for i in (1, 2):
        expected = reference_expand(
            layer.weight.bfloat16(), layer.codes[i - 1], layer.scales[i - 1], 64
        )
        torch.testing.assert_close(layer.effective(i), expected, atol=0, rtol=0)
    sum(layer(x, depth=d).float().square().mean() for d in range(3)).backward()
    assert layer.weight.grad.isfinite().all() and layer.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["tie_gdn", "tie_ffn", "tie_both"])
def test_factorial_offset_controls(mode):
    from occ_distill.evaluation.loop_controls import apply_intervention

    torch.manual_seed(97)
    model = nn.Module()
    model.layers = nn.ModuleList(source(i) for i in range(32)).bfloat16()
    original = list(model.layers)
    cfg = {
        "architecture": ARCHITECTURE,
        "active_groups": [3, 4, 6, 7],
        "schedules": {str(g): [0, 1, 2] for g in [3, 4, 6, 7]},
        "hard_shared": 1,
        "group_size": 16,
    }
    initialized = apply_intervention(model, cfg, "initialize")
    assert initialized["projections"] == 24 and len(model.layers) == 24
    keep = [id(b) for b in model.layers]
    assert all(id(original[g * 4 + 3]) in keep for g in range(8))
    assert all(id(original[g * 4 + j]) not in keep for g in [3, 4, 6, 7] for j in range(3))
    before = {n: p.clone() for n, p in model.state_dict().items()}
    effect = apply_intervention(model, cfg, mode)
    assert effect["masked_projections"] == (24 if mode == "tie_both" else 12)
    for name, value in model.state_dict().items():
        changed = not torch.equal(before[name], value)
        if not name.endswith(".codes"):
            assert not changed
        else:
            is_ffn = name.split(".")[-2] in ("up_proj", "down_proj", "gate_proj")
            assert changed == (mode == "tie_both" or is_ffn == (mode == "tie_ffn"))
            if changed:
                assert value.count_nonzero() == 0
    with pytest.raises(ValueError):
        apply_intervention(model, cfg, "initialize")
    with pytest.raises(ValueError):
        apply_intervention(model, cfg, "unrecognized")


def test_controls_require_same_trained_parent():
    from occ_distill.evaluation.loop_controls import validate_controls

    config = {
        "models": {"OCC": None, "Loop": {"weight": "a"}, "Tied": {"weight": "a"}},
        "controls": {"Tied": "tie_both"},
        "time_decode": "Loop",
    }
    assert validate_controls(config) == config["controls"]
    for control in [
        {"OCC": "tie_ffn"},
        {"Tied": "ignored"},
        {"Other": "tie_gdn"},
        {"Loop": "initialize"},
    ]:
        with pytest.raises(ValueError):
            validate_controls(dict(config, controls=control))
    config["models"]["Tied"] = {"weight": "other"}
    with pytest.raises(ValueError):
        validate_controls(config)
