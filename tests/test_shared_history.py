from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from occ_distill.models import shared_history as m
from occ_distill.training import memory_probe as p


def test_plan_and_byte_limits():
    p.validate(p.base.read(Path("configs/distillation/memory_probe.json")))
    assert m.budget("drop", 1, 64)["recurrent_saving"] == 2097152
    assert m.budget("drop", 1, 64)["projection_saving"] == 27525120
    assert m.budget("rrr", 1, 64)["projection_saving"] > 0
    with pytest.raises(ValueError):
        m.budget("rrr", 3, 64)


def test_rrr_is_optimal_for_augmented_design():
    torch.manual_seed(8)
    x = torch.randn(99, 16, dtype=torch.double)
    y = torch.randn(99, 20, dtype=torch.double)
    gram = x.T @ x
    left, right = m.reduced_rank(gram, x.T @ y, 4, 0.01)
    lam = gram.diagonal().mean() * 0.01
    design = torch.cat((x, torch.eye(16) * lam.sqrt()))
    target = F.pad(y, (0, 0, 0, 16))
    opt = torch.linalg.lstsq(design, target).solution
    v = torch.linalg.svd(design @ opt, full_matrices=False).Vh[:4]
    torch.testing.assert_close((left @ right).double(), opt @ v.T @ v, rtol=1e-4, atol=2e-6)
    assert torch.linalg.matrix_rank(left @ right) <= 4


def test_rereads_do_not_modify_first_state_or_see_future():
    torch.manual_seed(17)
    key = F.normalize(torch.randn(16, 3, 7), dim=-1)
    q1, q2, v = (torch.randn(16, 3, 7) for _ in range(3))
    a, b = torch.rand(16, 3), torch.rand(16, 3)
    y1, s1 = m.recurrent_reference(q1, key, v, a, b)
    y2, s2 = m.recurrent_reference(q2, key, v, a, b)
    torch.testing.assert_close(s1, s2)
    assert not torch.equal(y1, y2)
    v[6:] += 50
    key[6:] *= -1
    short, _ = m.recurrent_reference(q2, key, v, a, b)
    torch.testing.assert_close(y2[:6], short[:6])
    assert not torch.allclose(y2[6:], short[6:])


def test_active_scoring_and_random_controls():
    w = torch.tensor([[1.0, 2.0, 3.0, 1.0, 0.0, 0.0]])
    scores = m.importance(w, torch.ones(6), group=2)
    assert scores.tolist() == [5.0, 10.0, 0.0]
    assert m.channels(scores, 1, False, 11, group=2).tolist() == [4, 5]
    assert len(set(m.channels(scores, 2, True, 11, group=2).tolist())) == 4


@pytest.mark.parametrize("kind", m.KINDS)
def test_intervention_actually_discards_masked_teacher_outputs(kind):
    one = torch.ones(2, 7, 8)
    idx = torch.tensor([1, 4, 5])
    plan = dict(
        index=idx,
        random=idx,
        coef=torch.full((3,), 1.5),
        left=torch.ones(8, 1),
        right=torch.ones(1, 3),
    )
    intercept = m.combine(one, 2 * one, 3 * one, 4 * one, plan, kind)
    expected = dict(random=0, drop=0, query=4, read=3, fit=6, rrr=16)[kind]
    assert (intercept[:, :, idx] == expected).all()
    assert (intercept[:, :, [0, 2, 3, 6, 7]] == 1).all()
    changed = one.clone()
    changed[:, :, idx] = 1024
    torch.testing.assert_close(intercept, m.combine(changed, 2 * one, 3 * one, 4 * one, plan, kind))
