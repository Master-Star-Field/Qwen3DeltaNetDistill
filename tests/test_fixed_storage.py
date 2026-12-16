import pytest
import torch
import torch.nn.functional as F

from occ_distill.models import fixed_storage as f


def test_all_5bit_codes_and_true_size():
    x = torch.arange(-16, 16, dtype=torch.int8).repeat(6).reshape(3, 64)
    words = f.pack_codes(x)
    torch.testing.assert_close(f.unpack_codes(words), x)
    torch.manual_seed(2)
    w = torch.randn(533, 128, dtype=torch.bfloat16)
    w[0].zero_()
    store = {}
    out = f.convert(w, store, "q")
    assert f.payload(store) == w.numel() * 21 // 32
    torch.testing.assert_close(out, f.decode(store["q.q"], store["q.s"], 128))
    assert out[0].abs().sum() == 0
    assert (out.float() - w.float()).norm() / w.float().norm() < 0.065
    assert f.expected_bytes(0, 0) < f.LIMIT
    with pytest.raises(ValueError):
        f.convert(w, store, "q")


def test_two_vocabularies_exact_derivative_and_ce():
    torch.manual_seed(91)
    a, b = torch.randn(99, 16), torch.randn(99, 16)
    pred = torch.randn(1, 111, 16, requires_grad=True)
    ref = torch.randn_like(pred)
    labels = torch.randint(99, (1, 110))
    student = pred[0, :110] @ a.T
    teacher = ref[0, :110] @ b.T
    for t in (1, 1.5):
        losses, grad = f.logit_loss(pred, ref, labels, a, b, backward=True, smoothing=t)
        kl = (
            F.kl_div(
                (student / t).log_softmax(-1), (teacher / t).softmax(-1), reduction="batchmean"
            )
            * t
            * t
        )
        torch.testing.assert_close(losses[0], kl)
        torch.testing.assert_close(losses[1], F.cross_entropy(student, labels[0]))
        torch.testing.assert_close(grad, torch.autograd.grad(kl, pred, retain_graph=True)[0])
        assert grad[0, -1].abs().max() == 0
