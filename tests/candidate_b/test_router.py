import pytest
import torch

from occ_distill.candidate_b.protocol import MASKS, config
from occ_distill.candidate_b.routing import (
    DESIGN,
    FULL,
    RISK_KEYS,
    Prefix,
    Router,
    calibrate,
    candidates,
    label_schedule,
    router_loss,
    select,
    summarize,
    targets,
)


def test_prefix_is_invariant_to_future_tokens_and_chunking():
    torch.manual_seed(11)
    x = torch.randn(1, 9, 2560)
    a = Prefix(5)
    a.add(x)
    b = Prefix(5)
    b.add(x[:, :2])
    x[:, 5:] = 9999.0
    b.add(x[:, 2:8])
    b.add(x[:, 8:])
    assert a.value().shape == (5121,)
    torch.testing.assert_close(a.value(), b.value(), atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError):
        Prefix(1).value()


def test_schedule_contains_matched_subsets():
    c = config()
    units = [{"domain": str(i)} for i in range(7) for _ in range(160)]
    plan = label_schedule(units, c)
    assert plan == label_schedule(units, c)
    assert sum(map(len, plan)) == 5600
    assert sum(len(x) == 8 for x in plan) == 280
    assert all(() in x for x in plan)
    assert len(set(tuple(x[-1]) for x in plan)) == 20
    assert len(MASKS) == 26 and len(DESIGN[0]) == 15
    assert [sum(x) for x in DESIGN] == [0] + [1] * 5 + [3] * 10 + [6] * 10


def row(v):
    return dict.fromkeys(RISK_KEYS, v)


def test_regression_ignores_unmeasured_costs_and_budget():
    c = config()
    measured = {(): row(0.1), (2,): row(0.101), (5,): row(0.102), (2, 5): row(0.7)}
    y, valid, target = targets(measured, c)
    assert target == 1 and valid.sum() == 4
    inp = torch.randn(1, 9)
    model = Router(9)
    p, r = model.predict(inp)
    assert p.shape == (1, 4) and r.shape == (1, 26, 4)
    r.retain_grad()
    p.retain_grad()
    loss = router_loss((p, r), y[None], valid[None], target[None], c)
    loss.backward()
    assert not r.grad[0, ~valid].any() and not p.grad[0, 3].any()
    assert all(x.grad.isfinite().all() for x in model.parameters())


def fake_panel(v, triple=1, conf=0.98):
    offers = [dict(mask=tuple(range(2, 2 + n)), risk=0.1, confidence=conf) for n in range(1, 4)]
    costs = {(): row(0), (2,): row(v), (2, 3): row(v), (2, 3, 4): row(triple)}
    return [(str(d), offers, costs) for d in range(7) for _ in range(80)]


def test_calibration_cannot_force_skips_or_use_harmful_triples():
    c = config()
    for panel in (fake_panel(0.1), fake_panel(0.001, conf=0.1)):
        proof = calibrate(panel, c)
        assert proof["selected"]["policy"] == FULL
        assert proof["selected"]["mean_visits"] == 24
    panel = fake_panel(0.001)
    proof = calibrate(panel, c)
    assert proof["selected"]["mean_visits"] == 22
    assert proof["selected"]["policy"]["max_skips"] == 2
    assert select(panel[0][1], proof["selected"]["policy"]) == (2, 3)
    assert not summarize(panel, dict(max_skips=3, confidence=0.85, threshold=1), c)["safe"]
    with pytest.raises(ValueError):
        calibrate(panel[:-1], c)
    assert candidates(Router(4), torch.full((4,), float("nan"))) == []
    assert select([], proof["selected"]["policy"]) == ()


def test_policy_rejects_an_unsafe_subpopulation_even_when_the_mean_looks_good():
    panel = fake_panel(0.0001)
    panel[:80] = fake_panel(0.029)[:80]
    p = summarize(panel, dict(max_skips=1, confidence=0.5, threshold=0.5), config())
    assert p["delta"]["all"]["CE_text"] < 0.01 and not p["safe"]
