import pytest

torch = pytest.importorskip("torch")

from occ_distill.training.network import (  # noqa: E402
    nmse,
    acceptable,
    pair_order,
    logits_losses,
    sample_records,
)


def test_tiled_kl_matches_dense_loss_and_gradient():
    torch.manual_seed(47)
    hidden = torch.randn(1, 7, 5, requires_grad=True)
    teacher = torch.randn_like(hidden)
    embedding = torch.randn(11, 5)
    targets = torch.tensor([[2, 1, 3, 5, 7, 0]])
    kl, ce, gradient = logits_losses(
        hidden, teacher, embedding, targets, tile=2, weight=1 / 6, backward=True
    )
    ref = (teacher[:, :6] @ embedding.T).log_softmax(-1)
    logp = (hidden[:, :6] @ embedding.T).log_softmax(-1)
    expected_kl = (ref.exp() * (ref - logp)).sum()
    assert kl == pytest.approx(expected_kl.item())
    assert ce == pytest.approx(-logp.gather(-1, targets[..., None]).sum().item())
    (expected_grad,) = torch.autograd.grad(expected_kl / 6, hidden)
    torch.testing.assert_close(gradient, expected_grad)


def test_selection_rejects_regressions_and_preserves_input_order():
    original = {"kl": 0.3, "ce": 2.0, "boundary_nmse_1": 0.4}
    better = {"kl": 0.29, "ce": 2.001, "boundary_nmse_1": 0.35}
    assert acceptable(original, better, ["boundary_nmse_1"], 0.002)
    assert not acceptable(original, {**better, "ce": 2.003}, ["boundary_nmse_1"], 0.002)
    assert not acceptable(original, {**better, "boundary_nmse_1": 0.5}, ["boundary_nmse_1"], 0.002)
    assert pair_order([0, 5, 1, 0, 6, 0, 0], 2) == [1, 4]
    torch.testing.assert_close(
        nmse(torch.tensor([2.0, 2.0]), torch.tensor([1.0, 1.0])), torch.tensor(1.0)
    )


def test_record_sampling_keeps_full_sequences_and_fails_on_shortfall():
    records = [{"ids": list(range(n))} for n in range(1, 7)]
    sample = sample_records(records, 3, 4, 17)
    assert sorted(len(item["ids"]) for item in sample) == [2, 3, 4]
    assert sample == sample_records(records, 3, 4, 17)
    with pytest.raises(ValueError, match="complete sequences"):
        sample_records(records, 4, 4, 17)
