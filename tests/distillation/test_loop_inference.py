"""Small offline GDN integration test, using a transparent recurrence in place of FLA."""

import sys
import types
import importlib

import pytest
from occ_distill.models.loop_delta import LoopDeltaDecoder

import torch
import torch.nn.functional as F


def recurrence(q, k, v, g, beta, initial_state, **_):
    head_repeat = v.shape[2] // q.shape[2]
    q = F.normalize(q.float(), dim=-1).repeat_interleave(head_repeat, 2) / q.shape[-1] ** 0.5
    k = F.normalize(k.float(), dim=-1).repeat_interleave(head_repeat, 2)
    if initial_state is None:
        initial_state = q.new_zeros(q.shape[0], q.shape[2], q.shape[-1], v.shape[-1])
    memory = initial_state
    outputs = []
    for t in range(q.shape[1]):
        key = k[:, t, :, :, None]
        memory = memory * g[:, t, :, None, None].exp()
        residual = v[:, t].float() - (key * memory).sum(-2)
        memory = memory + key * (beta[:, t, :, None] * residual).unsqueeze(-2)
        outputs.append((memory * q[:, t, :, :, None]).sum(-2))
    return torch.stack(outputs, dim=1).to(v.dtype), memory


@pytest.fixture
def local_kernels(monkeypatch):
    pytest.importorskip("transformers")
    provider = types.ModuleType("fla.ops.gated_delta_rule")
    provider.chunk_gated_delta_rule = provider.fused_recurrent_gated_delta_rule = recurrence
    monkeypatch.setitem(sys.modules, provider.__name__, provider)
    names = (
        "occ_distill.models.blocks",
        "occ_distill.models.inference",
        "occ_distill.evaluation.engine",
    )
    old = {name: sys.modules.pop(name, None) for name in names}
    try:
        yield tuple(importlib.import_module(name) for name in names)
    finally:
        for name, previous in old.items():
            sys.modules.pop(name, None)
            if previous is not None:
                sys.modules[name] = previous


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
def test_recapture_restores_state_and_matches_eager(local_kernels):
    _, _, module = local_kernels
    engine = module.Engine.__new__(module.Engine)
    engine.graph = None
    weights = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)

    def forward(ids, offset, decode):
        state = engine.state
        state.recurrent[0].add_(ids)
        state.conv[0].add_(1)
        return F.linear((state.recurrent[0] + state.conv[0]).to(weights.dtype), weights)

    engine.forward = forward
    with torch.inference_mode():
        for batch in (1, 8, 1):
            ids = torch.arange(1, batch + 1, device="cuda")[:, None]
            state = engine.state = types.SimpleNamespace(
                recurrent={0: torch.zeros(batch, 256, device="cuda")},
                conv={0: torch.ones(batch, 256, device="cuda")},
                column=torch.tensor(29, device="cuda"),
            )
            engine.step_ids = torch.zeros_like(ids)
            engine.capture()
            assert state.column.item() == 29
            assert (state.recurrent[0] == 0).all() and (state.conv[0] == 1).all()
            for step in (1, 2):
                result = engine.step(ids)
                expected = F.linear(
                    ((ids + 1) * step + 1).expand(-1, 256).to(weights.dtype), weights
                )
                assert torch.equal(result, expected)
                assert state.column.item() == 29 + step
            engine.release_batch()
            assert engine.state is None and engine.graph is None


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")),
    ],
)
def test_loop_with_actual_qwen_gates_and_incremental_decode(device, local_kernels):
    blocks, _, _ = local_kernels
    cfg = blocks.Qwen3_5TextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
    )
    torch.manual_seed(29)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    original = torch.nn.ModuleList(blocks.Qwen3_5DecoderLayer(cfg, i) for i in range(3))
    original.to(device=device, dtype=dtype).eval().requires_grad_(False)
    blocks.patch_gdn(original)
    student = LoopDeltaDecoder(original[0], 32, originals=original).eval()
    for linear in student.projections.values():
        linear.fused = False
    x = torch.randn(2, 8, 64, device=device, dtype=dtype)
    valid = torch.ones(2, 8, dtype=torch.bool, device=device)
    valid[0, :2] = False
    state = blocks.State()
    y = student(x, attention_mask=valid, cache=state)
    y.float().square().mean().backward()
    assert all(m.weight.grad.isfinite().all() for m in student.projections.values())
    assert all(p.grad is None for p in original.parameters())
    static = types.SimpleNamespace(decode=True)
    static.recurrent, static.conv = student.allocate_state(2, device, dtype)
    with torch.inference_mode():
        z = torch.cat(
            [
                student(x[:, i : i + 1], attention_mask=valid[:, i : i + 1], cache=static)
                for i in range(x.shape[1])
            ],
            dim=1,
        )
    tol = 0.06 if device == "cuda" else 1e-5
    torch.testing.assert_close(y.float(), z.float(), atol=tol, rtol=tol)
    for i in range(3):
        torch.testing.assert_close(state.recurrent[i], static.recurrent[i], atol=tol, rtol=tol)
        torch.testing.assert_close(
            state.conv[i].float(), static.conv[i].float(), atol=tol, rtol=tol
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
def test_wrr_policy_backward_with_real_attention_and_response_offset(local_kernels):
    import copy

    from occ_distill.models.full_width import FullWidthDecoder
    from occ_distill.training.policy_probe import (
        sync_sampler,
        choose_params,
        backprop_group,
        score_response,
    )

    blocks, _, _ = local_kernels
    cfg = blocks.Qwen3_5TextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        vocab_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [2, 3, 3],
        },
    )
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(111)
    model = blocks.Qwen3_5TextModel(cfg)
    model.layers = torch.nn.ModuleList([FullWidthDecoder(model.layers[0], "wrr"), model.layers[3]])
    model.to(device="cuda", dtype=torch.bfloat16).eval().requires_grad_(False)
    model.layers[0].address.float()
    options = {"update_groups": [0], "context_chunk": 8, "clip": 0.2, "kl_weight": 0.04}
    params = choose_params(model, options)
    sampler = copy.deepcopy(model)
    for p in params.values():
        p.data = p.data.float()
    reference = copy.deepcopy(model)
    for p in params.values():
        p.requires_grad_(True)
    prompt = torch.arange(1, 19, device="cuda")
    seqs = [[21, 34, 11, 45], [55, 4, 19]]
    with torch.no_grad():
        expected = [
            score_response(reference, prompt, torch.tensor(c, device="cuda"), 0.8, 8).tolist()
            for c in seqs
        ]
        # A causal pass over the whole context must predict the same first action.
        ids = torch.tensor(prompt.tolist() + seqs[0][:-1], device="cuda")[None]
        state = blocks.State()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x, valid, mask, rope = blocks.masks_and_rope(
                reference, ids, ids.new_tensor([ids.numel()]), 0
            )
            for block in reference.layers:
                x = blocks.block_forward(block, x, state, valid, mask, rope)
            logits = F.linear(reference.norm(x), reference.embed_tokens.weight)
        actual = (logits[0, len(prompt) - 1].float() / 0.8).log_softmax(-1)[seqs[0][0]]
        assert float(actual) == pytest.approx(expected[0][0], abs=0.1)
    rec = {
        "prompt_ids": prompt.tolist(),
        "completion_ids": seqs,
        "score": [1, 0],
        "temperature": 0.8,
        "rollout_logprobs": expected,
    }
    opt = torch.optim.AdamW(params.values(), lr=1e-4)
    data = backprop_group(model, reference, rec, 0, options)
    assert data["clip_fraction"] == 0 and data["kl"] < 1e-5
    for p in params.values():
        assert p.grad.isfinite().all() and p.grad.abs().sum() > 0
    opt.step()
    assert sync_sampler(params, choose_params(sampler, options)) > 0
    assert all(p.grad is None for p in reference.parameters())

    # Compare batched supervised scoring with the policy sampler's response offset.
    from occ_distill.training.policy_warmup import batch, objective

    rows = [
        {
            "split": "train",
            "ids": prompt.tolist() + c,
            "roles": [0] * len(prompt) + [2] * (len(c) - 2) + [3, 1],
        }
        for c in seqs
    ]
    warm = {"padded_tokens": 32, "logit_chunk": 3}
    opt.zero_grad(set_to_none=True)
    losses, _, roles = batch(model, rows, 0, "train", warm)
    with torch.no_grad():
        checks = torch.cat(
            [-score_response(model, prompt, torch.tensor(c, device="cuda"), 1.0, 8) for c in seqs]
        )
    torch.testing.assert_close(losses, checks, rtol=0.01, atol=0.02)
    objective(losses, roles, 1.0).backward()
    assert {p for p in model.parameters() if p.grad is not None} == set(params.values())
    assert all(p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in params.values())


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")),
    ],
)
@pytest.mark.parametrize("active", [[3, 4, 6, 7], list(range(8))])
def test_load_all_replaced_layers_from_meta_has_identical_parameters_and_states(
    device, local_kernels, tmp_path, monkeypatch, active
):
    """The full loader sees no CUDA weights at replaced layer indices."""
    import json

    from occ_distill.models.loop_delta import ARCHITECTURE, make_groups

    blocks, loading, _ = local_kernels
    cfg = blocks.Qwen3_5TextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_conv_kernel_dim=4,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 8,
    )
    cfg._attn_implementation = "sdpa"
    dtype = torch.bfloat16
    called = []

    def setup(root, *, skip_layers=()):
        called.append(skip_layers)
        torch.manual_seed(34)
        model = torch.nn.Module()
        model.embed_tokens = torch.nn.Embedding(64, 64, device=device, dtype=dtype)
        model.layers = torch.nn.ModuleList()
        for i in range(32):
            if i in skip_layers:
                with torch.device("meta"):
                    layer = blocks.Qwen3_5DecoderLayer(cfg, i)
            else:
                torch.manual_seed(240 + i)
                layer = blocks.Qwen3_5DecoderLayer(cfg, i).to(device=device, dtype=dtype)
            model.layers.append(layer)
        blocks.patch_gdn(model)
        return model.eval().requires_grad_(False), cfg

    monkeypatch.setattr(loading, "load_teacher", setup)
    spec = dict(architecture=ARCHITECTURE, active_groups=active, group_size=32, hard_shared=1)
    basis = make_groups(setup(None)[0], spec, initialize=True)
    state = {k: v.detach().cpu().contiguous() for k, v in basis.state_dict().items()}
    # Mixed dtype payload also occurs when only the RL-updated matrices are FP32.
    torch.save(dict(groups=state), tmp_path / "training.pt")
    (tmp_path / "channel-selection.json").write_text(json.dumps(spec))
    for requested in [None, [6]]:
        old = loading.load_full_network(
            tmp_path, tmp_path, active_groups=requested, compact_loop=False
        ).to(dtype=dtype)
        new = loading.load_full_network(
            tmp_path, tmp_path, active_groups=requested, compact_loop=True
        ).to(dtype=dtype)
        use = active if requested is None else requested
        assert called[-2] == tuple(4 * k + i for k in use for i in (1, 2))
        assert called[-1] == tuple(4 * k + i for k in use for i in (0, 1, 2))
        default = loading.load_full_network(tmp_path, tmp_path, active_groups=requested)
        assert called[-1] == called[-2]
        default_state = default.state_dict()
        assert default_state.keys() == new.state_dict().keys()
        assert all(torch.equal(x, default_state[k]) for k, x in new.state_dict().items())
        before = old.state_dict()
        assert set(before) == set(new.state_dict())
        for key, x in new.state_dict().items():
            assert before[key].dtype == x.dtype and torch.equal(before[key], x), key
        pair = [
            [
                (layer.layer_idx, layer)
                for layer in net.layers
                if isinstance(layer, LoopDeltaDecoder)
            ]
            for net in (old, new)
        ]
        for (i, u), (j, v) in zip(*pair, strict=True):
            assert i == j and i // 4 in use and u.geometry == v.geometry
            for lin in [*u.projections.values(), *v.projections.values()]:
                assert lin.fused == (device == "cuda") and lin.forward_dtype == dtype
                lin.fused = False
            x = torch.randn(2, 5, 64, dtype=dtype, device=device)
            valid = torch.ones((2, 5), device=device, dtype=torch.bool)
            a, b = blocks.State(), blocks.State()
            with torch.inference_mode():
                assert torch.equal(
                    u(x, attention_mask=valid, cache=a), v(x, attention_mask=valid, cache=b)
                )
            assert set(a.recurrent) == set(b.recurrent) == set(range(i, i + 3))
            for ix in a.recurrent:
                assert torch.equal(a.recurrent[ix], b.recurrent[ix]) and torch.equal(
                    a.conv[ix], b.conv[ix]
                )
    if 2 not in active:
        with pytest.raises(ValueError, match="absent"):
            loading.load_full_network(tmp_path, tmp_path, active_groups=[2], compact_loop=True)
    with pytest.raises(ValueError, match="boolean"):
        loading.load_full_network(tmp_path, tmp_path, compact_loop="off")
