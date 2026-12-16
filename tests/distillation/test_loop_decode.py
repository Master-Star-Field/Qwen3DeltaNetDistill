import pytest
from occ_distill.models.loop_delta import LoopLinear, reference_expand
from occ_distill.models.loop_decode import configure, dispatch_shape, tiled_reference

import torch


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")),
    ],
)
@pytest.mark.parametrize("batch", [1, 8, 32])
def test_tiled_project_matches_materialized_weight(batch, device):
    torch.manual_seed(401)
    x = torch.randn(batch, 1, 640, device=device).bfloat16()
    codes = torch.randint(-127, 128, (59, 640), device=device, dtype=torch.int8)
    scales = (torch.rand(59, 10, device=device) * 0.0007).bfloat16()
    core = (torch.randn(59, 640, device=device) * 0.02).bfloat16()
    expanded = reference_expand(core, codes, scales, 64)
    expected = torch.nn.functional.linear(x, expanded)
    actual = tiled_reference(x, core, codes, scales, 64)
    torch.testing.assert_close(actual.float(), expected.float(), atol=0.01, rtol=0.01)
    # Native BF16 small GEMMs can accumulate partial reductions in BF16.
    # Verify the algorithm separately against full-precision accumulation.
    reference = torch.nn.functional.linear(x.double(), expanded.double()).bfloat16().float()
    assert (actual.float() - reference).norm() / reference.norm() < 0.002


def test_reject_unsafe_dispatch():
    x = torch.ones(8, 1, 512, dtype=torch.bfloat16)
    core = torch.ones(32, 512, dtype=torch.bfloat16)
    codes = torch.zeros_like(core, dtype=torch.int8)
    scales = torch.ones(32, 8, dtype=torch.bfloat16)
    assert dispatch_shape(x, core, codes, scales, 64) == (8, 32, 512)
    with pytest.raises(ValueError):
        dispatch_shape(x.repeat(1, 2, 1), core, codes, scales, 64)
    with pytest.raises(ValueError):
        dispatch_shape(x, core, codes, scales, 32)
    with pytest.raises(ValueError):
        dispatch_shape(x, core, codes.float(), scales, 64)
    with pytest.raises(ValueError):
        configure(torch.nn.Identity(), [1])


def test_decode_is_opt_in_and_does_not_change_checkpoint(monkeypatch):
    x = torch.ones(1, 1, 512, dtype=torch.bfloat16)
    native = torch.nn.Linear(512, 32, bias=False, dtype=torch.bfloat16)
    proj = LoopLinear(native, 64, trainable=False)
    proj.initialize([native.weight] * 3, 0)
    state = set(proj.state_dict())
    calls = []

    def mock_project(x, core, codes, scales, group):
        calls.append(tuple(x.shape))
        return tiled_reference(x, core, codes, scales, group)

    monkeypatch.setattr("occ_distill.models.loop_decode.project", mock_project)
    with torch.inference_mode():
        baseline = proj(x, depth=1)
    assert configure(proj, [1]) == 1
    proj(x, depth=2)
    assert not calls
    with torch.inference_mode():
        proj(x, depth=0)
        proj(x.repeat(1, 2, 1), depth=2)
        assert not calls
        torch.testing.assert_close(proj(x, depth=2), baseline, atol=0.01, rtol=0.01)
    assert len(calls) == 1 and set(proj.state_dict()) == state
    configure(proj)
    assert proj.decode_batches == ()


def test_logit_comparison_checks_conditional_output():
    from occ_distill.evaluation.loop_decode_probe import stats

    logits = torch.tensor([[2.0, 0.0], [1.0, -2.0]])
    report = stats(logits, logits.clone())
    assert report["agreement"] == 1 and report["kl"] == 0
    reversed_report = stats(logits, logits.flip(1))
    assert reversed_report["agreement"] == 0 and reversed_report["kl"] > 1
    with pytest.raises(ValueError):
        stats(logits, logits[0:1])
