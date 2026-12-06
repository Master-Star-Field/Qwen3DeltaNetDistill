import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

from occ.models.gated_delta import VARIANTS, Address, MemoryLayers, update  # noqa: E402

EXPECTED = {
    "sparse6": (730, 384),
    "tri6": (730, 384),
    "tri_stackbytes": (730, 264),
    "stack3": (2190, 264),
    "wrr": (674, 384),
    "ww": (674, 376),
    "wwr": (674, 376),
    "sparse_lag": (674, 384),
    "tri6_lag": (674, 384),
    "tri3": (674, 200),
    "stack3_lag": (2022, 216),
    "stack3_half": (2190, 264),
}


@pytest.mark.parametrize("variant", VARIANTS)
def test_reference_shape_causality_and_gradient(variant):
    torch.manual_seed(17)
    m = MemoryLayers(variant, 16, 8)
    x = torch.randn(2, 6, 16)
    x[:, -1] = x[:, 0]
    x.requires_grad_()
    full, state = m(x)
    left, first = m(x[:, :3])
    right, last = m(x[:, 3:], first)
    torch.testing.assert_close(torch.cat((left, right), dim=1), full)
    for a, b in zip(state, last, strict=True):
        torch.testing.assert_close(a.memory, b.memory)
        torch.testing.assert_close(a.history, b.history)
    assert sum(p.numel() for p in m.parameters()) == EXPECTED[variant][0]
    assert sum(s.memory[0].numel() + s.history[0].numel() for s in state) == EXPECTED[variant][1]
    full[:, -1].square().sum().backward()
    assert x.grad[:, :1].abs().sum() > 0
    assert x.grad.isfinite().all()


def test_extra_read_preserves_memory():
    m2 = MemoryLayers("ww", 16, 8)
    m3 = MemoryLayers("wwr", 16, 8)
    m3.load_state_dict(m2.state_dict())
    x = torch.randn(2, 7, 16)
    _, (a,) = m2(x)
    _, (b,) = m3(x)
    torch.testing.assert_close(a.memory, b.memory)
    torch.testing.assert_close(a.history, b.history)


def test_empty_state_delta_update():
    k = torch.tensor([[0.6, 0.8]])
    q = torch.tensor([[0.8, 0.6]])
    v = torch.tensor([[2.0, -3.0]])
    beta = torch.tensor([[0.65]])
    s = update(torch.zeros(1, 2, 2), k, v, torch.tensor([[0.4]]), beta)
    torch.testing.assert_close(
        (s * q.unsqueeze(-1)).sum(-2), beta * (q * k).sum(-1, keepdim=True) * v
    )


def test_sparse_logical_bank_support():
    address = Address(8, 4, 48, sparse=True)
    tokens = torch.nn.functional.normalize(torch.arange(1.0, 25.0).reshape(3, 8), dim=-1)
    logical = address(tokens).reshape(3, 12, 4)
    energy = logical.square().sum(-1)
    assert torch.all(energy.count_nonzero(-1) == 2)
    torch.testing.assert_close(energy.sum(-1), torch.ones(3))


@pytest.mark.parametrize("variant", ["tri6", "wwr"])
def test_padding_preserves_state(variant):
    model = MemoryLayers(variant, 16, 8)
    inputs = torch.randn(1, 5, 16)
    mask = torch.tensor([[True, True, False, False, False]])
    _, (padded,) = model(inputs, mask=mask)
    _, (prefix,) = model(inputs[:, :2])
    torch.testing.assert_close(padded.memory, prefix.memory)
    torch.testing.assert_close(padded.history, prefix.history)
