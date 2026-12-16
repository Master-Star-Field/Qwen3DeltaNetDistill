from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from occ_distill.models import skip_rank as skip
from occ_distill.training import skip_probe as exp


class Mock:
    schedule = (0, 1, 2)
    layer_idx = 0
    input_mix = torch.tensor([0.14, 0.12])

    def _iterate(self, h, d, cache, valid, scan):
        cache.calls.append(d)
        return h + float(d + 1)


def state():
    return SimpleNamespace(calls=[])


def test_protocol_and_balance():
    exp.validate(exp.base.read(Path("configs/distillation/skip_probe.json")))
    routes = skip.schedule(256, 8123)
    assert set(Counter(routes).values()) == {16}
    assert routes == skip.schedule(256, 8123)
    assert routes != skip.schedule(256, 8199)
    with pytest.raises(ValueError):
        skip.schedule(250, 91)


@pytest.mark.parametrize("kind", skip.ARMS)
@pytest.mark.parametrize("d", [1, 2])
def test_actual_skip_without_reference_leakage(kind, d):
    x = torch.randn(1, 7, 8)
    bank = skip.SkipBank(8, 3, kind)
    tr, aux, ev = state(), state(), state()
    a, loss = skip.visit(Mock(), x, tr, None, None, (0, d), bank, measure=True, reference_state=aux)
    b, z = skip.visit(Mock(), x, ev, None, None, (0, d), bank)
    assert ev.calls == tr.calls == [i for i in range(3) if i != d]
    assert aux.calls == [d] and z is None
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(loss, torch.tensor(1.0))
    loss.backward()
    assert bank.arms[d - 1].bias.grad.abs().max() > 0
    assert bank.arms[d].bias.grad is None
    with pytest.raises(ValueError):
        skip.visit(Mock(), x, ev, None, None, (0, d), bank, measure=True, reference_state=ev)


def test_causal_policy_and_indices():
    x = torch.eye(16)
    cost = 1 - x
    choices = skip.fit_routes(x, cost, x[:4], neighbors=1)
    assert choices["knn"] == [0, 1, 2, 3]
    assert exp.select(cost.tolist(), choices["knn"] * 4)[:4] == [0] * 4
    with pytest.raises(ValueError):
        exp.select(cost.tolist(), [0, 1])
    with pytest.raises(ValueError):
        skip.fit_routes(x, cost[:, 1:], x[:4])


def test_recovery_reference_cannot_receive_gradients():
    x = torch.randn(8, 8, requires_grad=True)
    y = torch.randn(8, 8, requires_grad=True)
    ref = torch.randn(8, 8, requires_grad=True)
    skip.recover(x, y, ref).backward()
    assert x.grad is None and ref.grad is None
    assert y.grad is not None


def test_reject_answer_feature():
    model = SimpleNamespace()
    row = SimpleNamespace(ids=torch.arange(16)[None], assistant_targets=torch.ones(1, 15))
    with pytest.raises(ValueError, match="Answer"):
        exp.features(model, [[row]])


def test_route_summary_is_arithmetic_task_mean():
    matrix = [
        [{"kl": float(i + j), "ce": float(i - j), "state_nmse": 0.0} for i in range(16)]
        for j in range(2)
    ]
    summary = exp.summarize(matrix)
    assert summary["scores"]["kl"] == 8.0
    assert summary["by_route"][3]["ce"] == 2.5
