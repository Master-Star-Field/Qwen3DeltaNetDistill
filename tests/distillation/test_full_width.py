import copy
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from occ_distill.models.full_width import VARIANT_NAMES, FullWidthDecoder, delta_scan  # noqa: E402


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_tri3_scan_matches_recurrence_and_gradients(device):
    torch.manual_seed(29)
    q = torch.randn(2, 4, 17, 12, device=device, requires_grad=True)
    k = torch.nn.functional.normalize(torch.randn_like(q), dim=-1).requires_grad_()
    v = torch.randn(2, 4, 17, 5, device=device, requires_grad=True)
    gates = torch.randn(2, 4, 17, device=device, requires_grad=True)
    decay = -torch.nn.functional.softplus(gates)
    beta = gates.sigmoid()
    initial = torch.randn(2, 4, 12, 5, device=device)
    read, final = delta_scan(q, k, v, decay, beta, initial, chunk_size=6)

    memory = initial
    expected = []
    for i in range(q.shape[-2]):
        key = k[..., i, :, None]
        query = q[..., i, :, None]
        memory = memory * decay[..., i, None, None].exp()
        error = v[..., i, :] - (memory * key).sum(-2)
        memory = memory + key * (beta[..., i, None] * error).unsqueeze(-2)
        expected.append((memory * query).sum(-2))

    reference = torch.stack(expected, dim=-2)
    torch.testing.assert_close(read, reference, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(final, memory, atol=2e-5, rtol=2e-5)

    inputs = (q, k, v, gates)
    actual_grads = torch.autograd.grad(
        read.square().mean() + final.square().mean(), inputs, retain_graph=True
    )
    expected_grads = torch.autograd.grad(reference.square().mean() + memory.square().mean(), inputs)
    for actual, expected_gradient in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected_gradient, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("variant", VARIANT_NAMES)
def test_decoder_preserves_chunk_and_padding_state(variant):
    torch.manual_seed(29)
    hidden = 16
    native = SimpleNamespace(
        layer_idx=12,
        num_k_heads=2,
        num_v_heads=4,
        head_k_dim=8,
        head_v_dim=8,
        in_proj_qkv=nn.Linear(hidden, 64, bias=False),
        in_proj_z=nn.Linear(hidden, 32, bias=False),
        in_proj_a=nn.Linear(hidden, 4, bias=False),
        in_proj_b=nn.Linear(hidden, 4, bias=False),
        out_proj=nn.Linear(32, hidden, bias=False),
    )
    source = SimpleNamespace(
        linear_attn=native,
        input_layernorm=nn.RMSNorm(hidden),
        post_attention_layernorm=nn.RMSNorm(hidden),
        mlp=nn.Linear(hidden, hidden, bias=False),
    )
    block = FullWidthDecoder(source, variant)
    x = torch.randn(2, 9, hidden)
    valid = torch.tensor([[False] * 2 + [True] * 7, [True] * 6 + [False] * 3])

    def cache():
        return SimpleNamespace(recurrent={}, conv={})

    full, chunks, decode = cache(), cache(), cache()
    expected = block(x, attention_mask=valid, cache=full)
    if variant == "wrr":
        with torch.inference_mode():
            inference = cache()
            actual_inference = block(x.repeat(1, 32, 1), cache=inference)
        reference_cache = cache()
        reference = block(x.repeat(1, 32, 1), cache=reference_cache)
        torch.testing.assert_close(actual_inference, reference, atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(inference.recurrent[12], reference_cache.recurrent[12])
        torch.testing.assert_close(inference.conv[12], reference_cache.conv[12])
        window = cache()
        block.wrr_prefill_chunk = 64
        with torch.inference_mode():
            actual_window = block(x.repeat(1, 32, 1), cache=window)
        torch.testing.assert_close(actual_window, actual_inference, atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(window.recurrent[12], inference.recurrent[12])
        torch.testing.assert_close(window.conv[12], inference.conv[12])
        block.wrr_prefill_chunk = None
    actual = torch.cat(
        [
            block(x[:, a:b], attention_mask=valid[:, a:b], cache=chunks)
            for a, b in ((0, 3), (3, 5), (5, 9))
        ],
        dim=1,
    )
    per_token = torch.cat(
        [
            block(x[:, i : i + 1], attention_mask=valid[:, i : i + 1], cache=decode)
            for i in range(x.shape[1])
        ],
        dim=1,
    )
    torch.testing.assert_close(actual[valid], expected[valid], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(per_token[valid], expected[valid], atol=2e-5, rtol=2e-5)
    for result in (chunks, decode):
        torch.testing.assert_close(result.recurrent[12], full.recurrent[12])
        torch.testing.assert_close(result.conv[12], full.conv[12])
    assert block.qkv.weight.shape == native.in_proj_qkv.weight.shape
    torch.testing.assert_close(block.qkv.weight, native.in_proj_qkv.weight)
    assert block.qkv.weight is not native.in_proj_qkv.weight
    loss = actual[valid].square().mean()
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in block.parameters())
    cloned = copy.deepcopy(block)
    cloned.load_state_dict(block.state_dict(), strict=True)

    if variant == "wrr":
        # A chunk boundary and gaps in the valid-token mask exercise carried memory and keys.
        tokens = torch.randn(2, 67, hidden, requires_grad=True)
        mask = torch.ones(2, 67, dtype=torch.bool)
        mask[0, 4:7] = False
        mask[1, 64:] = False
        memory, history = block.allocate_state(2, tokens.device, tokens.dtype)
        memory.normal_(std=0.03)
        history.normal_(std=0.03)
        parallel = block.write_read_read(tokens, memory, history, mask)
        serial = block.multiple_actions(tokens, memory, history, mask)
        for observed, reference in zip(parallel, serial, strict=True):
            torch.testing.assert_close(observed, reference, atol=3e-5, rtol=3e-5)
        for index in (0, 4, 66):
            args = (tokens[:, index : index + 1], memory, history, mask[:, index : index + 1])
            for observed, reference in zip(
                block.wrr_decode(*args), block.multiple_actions(*args), strict=True
            ):
                torch.testing.assert_close(observed, reference, atol=3e-5, rtol=3e-5)
        single = (tokens[:, :1], memory, history, mask[:, :1])
        block.set_wrr_depth(1)
        short = block.wrr_decode(*single)
        with torch.inference_mode():
            block.set_wrr_depth(halt_rms=1e6)
            adaptive = block.wrr_decode(*single)
        for actual, expected in zip(adaptive, short, strict=True):
            torch.testing.assert_close(actual, expected)
        one_step = block.multiple_actions(*single)
        for actual, expected in zip(short[1:], one_step[1:], strict=True):
            torch.testing.assert_close(actual, expected)
        block.set_wrr_depth()
        block.set_wrr_loop_ffn(True)
        loop_full, loop_serial = cache(), cache()
        full_output = block(x, attention_mask=valid, cache=loop_full)
        serial_output = torch.cat(
            [
                block(x[:, j : j + 1], attention_mask=valid[:, j : j + 1], cache=loop_serial)
                for j in range(x.shape[1])
            ],
            dim=1,
        )
        torch.testing.assert_close(full_output[valid], serial_output[valid], atol=3e-5, rtol=3e-5)
        torch.testing.assert_close(loop_full.recurrent[12], loop_serial.recurrent[12])
        torch.testing.assert_close(loop_full.conv[12], loop_serial.conv[12])
        block.set_wrr_loop_ffn(False)
        baseline = block(x, attention_mask=valid, cache=cache())
        assert not torch.allclose(full_output[valid], baseline[valid])
        inputs = (
            tokens,
            block.qkv.weight,
            block.output.weight,
            block.output_gate.weight,
            block.decay.weight,
            block.write_gate.weight,
            block.retention,
        )
        grads = [
            torch.autograd.grad(sum(value.square().mean() for value in path), inputs)
            for path in (parallel, serial)
        ]
        for observed, reference in zip(*grads, strict=True):
            torch.testing.assert_close(observed, reference, atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("variant", VARIANT_NAMES)
def test_single_head_matches_main_block(variant):
    from occ.models.gated_delta import GatedDeltaBlock

    torch.manual_seed(37)
    width = 8
    original = GatedDeltaBlock(width, width, variant)
    qkv, gate, a, b = original.project.weight.detach().split((3 * width, width, 1, 1))
    native = SimpleNamespace(
        layer_idx=0,
        num_k_heads=1,
        num_v_heads=1,
        head_k_dim=width,
        head_v_dim=width,
        in_proj_qkv=nn.Linear(width, 3 * width, bias=False),
        in_proj_z=nn.Linear(width, width, bias=False),
        in_proj_a=nn.Linear(width, 1, bias=False),
        in_proj_b=nn.Linear(width, 1, bias=False),
        out_proj=original.output,
    )
    for projection, weight in zip(
        (native.in_proj_qkv, native.in_proj_z, native.in_proj_a, native.in_proj_b),
        (qkv, gate, a, b),
        strict=True,
    ):
        projection.weight = nn.Parameter(weight.clone())

    source = SimpleNamespace(
        linear_attn=native,
        input_layernorm=nn.RMSNorm(width, eps=1e-5, elementwise_affine=False),
        post_attention_layernorm=nn.Identity(),
        mlp=nn.Linear(width, width, bias=False),
    )
    with torch.no_grad():
        source.mlp.weight.zero_()
        block = FullWidthDecoder(source, variant)
        sample = torch.randn(2, 9, width)
        mask = torch.tensor([[False] * 2 + [True] * 7, [True] * 6 + [False] * 3])
        expected, old_state = original(sample, mask=mask)
        cache = SimpleNamespace(recurrent={}, conv={})
        actual = block(sample, attention_mask=mask, cache=cache)
    torch.testing.assert_close(actual[mask], expected[mask], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        cache.recurrent[0].squeeze(1), old_state.memory, atol=2e-5, rtol=2e-5
    )
