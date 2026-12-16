from types import SimpleNamespace
from collections import Counter
from dataclasses import replace

import pytest
from occ_distill.training.balanced_dev import DOMAINS
from occ_distill.training.domain_accumulation import (
    Update,
    schedule,
    gradients,
    fingerprint,
    distill_gradients,
)

import torch


def sample():
    return [
        dict(record_id=f"{domain}-{i}", recovery_domain=domain, ids=list(range(2 + i)))
        for domain, count in [("math", 25), ("ordering", 12), ("replay_1", 19), ("count_tags", 5)]
        for i in range(count)
    ]


def test_schedule_is_balanced_and_resume_is_exact():
    rows = sample()
    steps = schedule(rows, seed=2926, rounds=5)
    assert len(steps) == 20
    assert [i for t in steps for i in t.indices] != list(range(61))
    assert sorted(i for t in steps for i in t.indices) == list(range(61))
    assert sum(t.tokens for t in steps) == sum(len(r["ids"]) for r in rows)
    for start in range(0, len(steps), 4):
        assert Counter(t.domain for t in steps[start : start + 4]) == Counter(DOMAINS)
    for domain in DOMAINS:
        lengths = [len(t.indices) for t in steps if t.domain == domain]
        assert max(lengths) - min(lengths) <= 1
    same = schedule(rows, seed=2926, rounds=5)
    assert steps[7:] == same[7:]
    h = fingerprint(rows, steps, manifest="f" * 64)
    assert h == fingerprint(rows, same, manifest="f" * 64)
    assert h != fingerprint(rows, same, manifest="e" * 64)
    assert h != fingerprint(rows, schedule(rows, seed=1, rounds=5), manifest="f" * 64)
    for v in (
        steps[:-1],
        steps[4:],
        steps[:4] + steps[:4],
        steps[:2] + (replace(steps[2], tokens=10**6),) + steps[3:],
    ):
        with pytest.raises(ValueError):
            fingerprint(rows, v, manifest="f" * 64)


def test_wrong_documents_rejected():
    rows = sample()
    for data in (
        rows + rows[:1],
        rows[5:56],
        rows + [dict(record_id="other", ids=[1], recovery_domain="math")],
    ):
        with pytest.raises(ValueError):
            schedule(data, seed=1, rounds=5)
    for r in (False, 0, 6):
        with pytest.raises(ValueError):
            schedule(rows, seed=1, rounds=r)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("limit", [0.5, 50])
def test_gradient_matches_clipped_joint_mean(device, limit):
    update = Update("math", (0, 1, 2), 9)
    p = torch.nn.Parameter(torch.tensor([2.0, -3.0], device=device))
    q = torch.nn.Parameter(p.detach().clone())
    features = torch.tensor([[3.0, 2.0], [-2.0, 7.0], [5.0, 0.01]], device=device)

    def action(i):
        objective = (features[i] @ p).square()
        objective.backward()
        return i + 2, dict(total=float(objective.detach()))

    stats, norm = gradients(update, [p], action, limit=limit)
    loss = torch.stack([(x @ q).square() for x in features]).mean()
    loss.backward()
    ref = torch.nn.utils.clip_grad_norm_([q], limit)
    assert norm == pytest.approx(float(ref))
    assert stats["total"] == pytest.approx(loss.item())
    torch.testing.assert_close(p.grad, q.grad)
    # Opposite residuals are allowed to cancel before one shared clipping.
    p.grad = None

    def opposite(i):
        ((1 if i == 0 else -1.0) * (100.0 - i) * p[0]).backward()
        return 2, dict(total=0.0)

    _, norm = gradients(Update("math", (0, 1), 4), [p], opposite, limit=limit)
    assert norm == 0.5 and p.grad[0] > 0.49


def test_rejected_group_leaves_no_gradient():
    p = torch.nn.Parameter(torch.tensor([0.1]))

    def action(i):
        p.sum().backward()
        return 2, dict(total=1.0 if i == 0 else float("nan"))

    with pytest.raises(ValueError, match="Nonfinite"):
        gradients(Update("math", (0, 1), 4), [p], action, limit=0.5)
    assert p.grad is None
    with pytest.raises(ValueError, match="Incomplete"):
        gradients(Update("math", (0,), 7), [p], action, limit=0.5)
    assert p.grad is None
    for v in ([p, p], [], [torch.nn.Parameter(p.bfloat16())]):
        with pytest.raises(ValueError):
            gradients(Update("math", (0,), 2), v, action, limit=0.5)


def test_cache_is_reset_for_each_example(monkeypatch):
    from occ_distill.training import network

    p = torch.nn.Parameter(torch.zeros(2))
    rows = sample()
    teacher = object()
    called = []

    def cache(model, data, width, *, global_only):
        assert model is teacher and global_only and len(data) == 1 and width == 512
        called.append(data[0]["record_id"])
        return [[SimpleNamespace(ids=torch.tensor(data[0]["ids"]))]]

    def forward(model, groups, chunks, cfg, *, phase, backward):
        assert model is teacher and phase == "global" and backward and groups == [p]
        n = chunks[0].ids.numel()
        (n * p.sum()).backward()
        return dict(total=n)

    monkeypatch.setattr(network, "teacher_cache", cache)
    monkeypatch.setattr(network, "sequence", forward)
    cfg = dict(chunk_tokens=512, gradient_clip=0.5)
    result, norm = distill_gradients(Update("math", (5, 4), 13), [p], teacher, [p], rows, cfg)
    assert result == dict(total=6.5)
    assert called == ["math-5", "math-4"] and norm == pytest.approx(6.5 * 2**0.5)
    assert p.grad.norm() == pytest.approx(0.5)
