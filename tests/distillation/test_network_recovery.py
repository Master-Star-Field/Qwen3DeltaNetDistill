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
    kl, ce, weighted, gradient = logits_losses(
        hidden, teacher, embedding, targets, tile=2, weight=1 / 6, backward=True
    )
    ref = (teacher[:, :6] @ embedding.T).log_softmax(-1)
    logp = (hidden[:, :6] @ embedding.T).log_softmax(-1)
    expected_kl = (ref.exp() * (ref - logp)).sum()
    assert kl == pytest.approx(expected_kl.item())
    assert weighted == pytest.approx(ce)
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


def test_answer_ce_gradient_ignores_prompt_and_keeps_diagnostic_ce():
    torch.manual_seed(73)
    student = torch.randn(1, 4, 3, requires_grad=True)
    teacher = student.detach().clone()
    embedding = torch.randn(7, 3)
    targets = torch.tensor([[2, 1, 3, 5]])
    mask = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
    kl, ce, weighted, gradient = logits_losses(
        student,
        teacher,
        embedding,
        targets,
        2,
        0.25,
        True,
        ce_weight=0.5,
        ce_token_weights=mask,
    )
    logits = student @ embedding.T
    per_token = torch.nn.functional.cross_entropy(logits[0], targets[0], reduction="none")
    (expected,) = torch.autograd.grad((per_token * mask[0]).sum() * 0.125, student)
    assert kl == pytest.approx(0.0, abs=1e-6)
    assert ce == pytest.approx(per_token.sum().item())
    assert weighted == pytest.approx((per_token * mask[0]).sum().item())
    torch.testing.assert_close(gradient, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("temperature", [1.0, 1.7])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_analytic_projection_gradient_matches_autograd(temperature, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(68)
    student = torch.randn(1, 13, 64, device=device)
    teacher = torch.randn_like(student)
    embedding = torch.randn(192, 64, device=device)
    targets = torch.randint(0, 192, (1, 12), device=device)
    targets[0, 5] = -100
    weights = torch.randn(1, 12, device=device).abs() + 1
    assistant = torch.zeros_like(weights)
    assistant[..., 4:8] = 2
    kwargs = {
        "temperature": temperature,
        "ce_weight": 0.63,
        "token_weights": weights,
        "ce_token_weights": assistant,
    }
    args = (student, teacher, embedding, targets, 5, 0.05, True)
    reference = logits_losses(*args, **kwargs)
    analytic = logits_losses(*args, **kwargs, analytic_gradient=True)
    assert analytic[:3] == reference[:3]
    tolerance = 0.004 if device == "cuda" else 1e-6
    torch.testing.assert_close(analytic[3], reference[3], atol=tolerance, rtol=tolerance)
    assert not analytic[3][0, -1].count_nonzero()
