"""CPU only. Compare the guards to an independent untiled autograd objective."""

import copy
from collections import Counter

import pytest
import torch

from occ_distill.candidate_b.objective import logits_loss, update_error
from occ_distill.candidate_b.protocol import config, fingerprint, read, route_plan
from occ_distill.candidate_b.study import PLUS, dev_metrics, extended, profiles


def test_same_release_budget_and_suffix():
    original = config()
    frozen, trial = profiles(True)
    assert original == config() and profiles()[0] == original
    assert trial["data_config_sha256"] == fingerprint(frozen)
    assert trial["name"] not in (frozen["name"], original["name"])
    assert trial["checkpoint_interval"] == frozen["checkpoint_interval"] == 0
    assert {k for k in frozen if original[k] != frozen[k]} == {
        "name",
        "min_free_GiB",
        "checkpoint_interval",
    }
    for k in (
        "seed",
        "tokens",
        "mixture",
        "ranks",
        "optimizer",
        "router",
        "teacher",
        "packed_limit",
    ):
        assert trial[k] == frozen[k] == original[k]
    plan = route_plan(trial)
    assert plan[:1600] == [()] * 1600
    assert plan[1600:] == route_plan(original)[1600:]
    assert Counter(map(len, plan)) == {0: 1600, 1: 1920, 2: 3520, 3: 960}


@pytest.mark.parametrize(
    "key,value",
    [
        ("bridge_floor", 0.0),
        ("verified_gap_weight", -1),
        ("protect_verified", "false"),
        ("full_only_steps", True),
        ("short_ramp_steps", 6401),
        ("bridge_update_weight", float("nan")),
        ("name", "../other"),
        ("name", "annekov_sid_noise_test_106"),
        ("unknown", 0),
        ("base_release", dict(name="a", min_free_GiB=16, checkpoint_interval=1)),
    ],
)
def test_bad_recipe_fails_closed(key, value):
    with pytest.raises(ValueError):
        extended(config(), {**read(PLUS), key: value})


@pytest.mark.parametrize("peer_on", [True, False])
@pytest.mark.parametrize("tile", [1, 3, 128])
@pytest.mark.parametrize("guard", [True, False])
def test_extra_gradients(peer_on, tile, guard):
    loss = profiles(True)[1]["loss"]
    loss["protect_verified"] = guard
    # Correct but weaker teacher, lagging student, wrong reference, positive set,
    # wrong choice, unverified text, padding. Duplicated examples test batch offsets.
    t = (
        torch.tensor(
            [
                [2.0, 0, 0, 0, 0],
                [7, 0, 0, 0, 0],
                [0, 5, 0, 0, 0],
                [3, 1, 4, 0, 7],
                [0, 4, 1, 0, 9],
                [0, 1, 2, 4, 1],
                [7, 1, 0, 0, 0],
            ]
        )
        .repeat(2, 1, 1)
        .requires_grad_()
    )
    z = (
        torch.tensor(
            [
                [6.0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [3, 0, 0, 0, 0],
                [1, 2, 0, 0, 8],
                [4, 0, 1, 0, 8],
                [1, 2, 3, 0, 2],
                [2, 0, 0, 0, 0],
            ]
        )
        .repeat(2, 1, 1)
        .requires_grad_()
    )
    f = t.detach().clone()
    f[:, 1] = torch.tensor([0.0, 5, 0, 0, 0])
    f[:, 2] = torch.tensor([6.0, 0, 0, 0, 0])
    f[:, 3] = torch.tensor([7.0, 1, 1, 0, 9])
    peer = f.requires_grad_() if peer_on else None
    valid = torch.tensor([[1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool).repeat(2, 1)
    ans = torch.tensor([[1, 1, 1, 1, 1, 0, 0]], dtype=torch.bool).repeat(2, 1)
    gold = torch.tensor([[1, 1, 1, 0, 0, 0, 0]], dtype=torch.bool).repeat(2, 1)
    opts = dict(all=[0, 1, 2], positive=[0, 2])
    batch = dict(
        labels=torch.zeros(2, 7, dtype=torch.long),
        answers=ans,
        gold=gold,
        choices=[(i, j, opts) for i in (0, 1) for j in (3, 4)],
    )
    grad, stats = logits_loss(z, t, batch, valid, (12, 10, 10), loss, peer, tile=tile)
    expected = 0.0
    for i in range(2):
        for j in range(6):

            def nll(raw, j=j):
                if j in (3, 4):
                    return raw[:3].logsumexp(0) - raw[[0, 2]].logsumexp(0)
                return -raw.log_softmax(-1)[0]

            def accepts(raw, j=j):
                return int(raw[:3].argmax()) in (0, 2) if j in (3, 4) else int(raw.argmax()) == 0

            def kl(ref, raw):
                p = ref.log_softmax(-1)
                return (p.exp() * (p - raw.log_softmax(-1))).sum()

            student, teacher = z[i, j], t[i, j].detach()
            full = f[i, j].detach()
            verified = j < 5
            q = nll(student)
            ok = not verified or accepts(teacher)
            if ok and (not guard or not verified or nll(teacher) <= q.detach() + 0.02):
                expected += (0.5 / 12 + int(verified) * 0.5 / 10) * kl(teacher, student)
            if (
                peer_on
                and ok
                and (
                    not guard or not verified or (accepts(full) and nll(full) <= q.detach() + 0.02)
                )
            ):
                expected += 0.25 / 12 * kl(full, student)
            if verified:
                expected += 0.25 / 10 * q
                refs = [nll(x) for x in ([teacher, full] if peer_on else [teacher]) if accepts(x)]
                if refs:
                    expected += 0.10 / 10 * (q - min(refs) - 0.02).relu()
    torch.testing.assert_close(stats["objective"], expected)
    torch.testing.assert_close(grad, torch.autograd.grad(expected, z)[0], atol=2e-7, rtol=2e-5)
    assert not grad[~valid].any() and t.grad is None and f.grad is None
    assert stats["gold_error"] == pytest.approx(0.4)
    assert stats["gold_recovered"] == pytest.approx(0.4)
    assert stats["gold_lost"] == pytest.approx(0.4)
    assert stats["teacher_weaker"] > 0
    assert bool(stats["peer_blocked"]) == peer_on
    blank, score = logits_loss(
        z, t, batch, valid, (12, 10, 10), loss, peer, backward=False, tile=tile
    )
    assert blank is None
    torch.testing.assert_close(stats, score)


def test_probe_balances_sources_and_rejects_other_splits():
    from types import SimpleNamespace

    from occ_distill.candidate_b.rank_probe import anchors

    c = profiles(True)[1]
    c["mixture"] = [dict(domain="math")]
    rows = [
        dict(sha="x", n=3, src="graph"),
        dict(sha="b", n=12, src="dm"),
        dict(sha="a", n=17, src="dm"),
        dict(sha="0", n=1026, src="long"),
    ]
    unit = dict(partition="train", domain="math", rows=rows)
    corpus = SimpleNamespace(units={"train": [unit]})
    assert [r["sha"] for _, r in anchors(corpus, c)] == ["a", "x"]
    unit["partition"] = "calibration"
    with pytest.raises(ValueError, match="reserved"):
        anchors(corpus, c)


def test_probe_hooks_leave_no_parameters_or_muted_activations_behind():
    from occ_distill.candidate_b.model import StepProjection
    from occ_distill.candidate_b.rank_probe import ablate, tile_bytes

    weights = [torch.randn(32, 32) for _ in range(3)]
    p = StepProjection(weights, [torch.ones(32)] * 3, 32, 91, allow_skip=True).eval()
    assert tile_bytes(p) == 2 * (2 * (32 * 64 + 33) + 1)
    x = torch.randn(3, 32)
    with pytest.raises(ValueError):
        p(x, depth=1, mute_last=True)
    with torch.inference_mode():
        orig = p(x, depth=1)
        with ablate(p, 1):
            torch.testing.assert_close(p(x, depth=1), p(x, depth=0))
            torch.testing.assert_close(p(x, depth=2), p(x, depth=0))
        torch.testing.assert_close(p(x, depth=1), orig)
        with pytest.raises(RuntimeError, match="incomplete"):
            with ablate(p, 2):
                p(x, depth=1)
        with pytest.raises(ArithmeticError):
            with ablate(p, 1):
                raise ArithmeticError
        torch.testing.assert_close(p(x, depth=1), orig)


def test_unverified_updates_use_original_kd():
    base, study = profiles(True)
    z, t, f = torch.randn(3, 2, 5, 13)
    m = torch.ones(2, 5, dtype=torch.bool)
    b = dict(labels=torch.randint(13, (2, 5)), answers=m, gold=~m, choices=[])
    ref, ref_s = logits_loss(z, t, b, m, (10, 10, 0), base["loss"], f)
    g, s = logits_loss(z, t, b, m, (10, 10, 0), study["loss"], f)
    torch.testing.assert_close(g, ref)
    assert s["verified_gap"] == 0 and ref_s["objective"] == s["objective"]


def test_update_error_masks_and_detaches_all_targets():
    actual = torch.tensor([[[2.0, 0.0], [4.0, 8.0]]], requires_grad=True)
    target = torch.tensor([[[1.0, 0.0], [1.0, 1.0]]], requires_grad=True)
    power = torch.tensor([[50.0, 20.0]], requires_grad=True)
    active = torch.tensor([[True, False]])
    result = update_error({2: actual}, {2: (target, power)}, active, 0.01)
    assert result.item() == pytest.approx(torch.log1p(torch.tensor(0.5)).item())
    result.backward()
    assert actual.grad[0, 0, 0] > 0 and not actual.grad[0, 1].any()
    assert target.grad is None and power.grad is None
    assert update_error({2: target}, {2: (target, power)}, active, 0.01) == 0
    assert update_error({2: actual}, {2: (target, power)}, ~torch.ones_like(active), 0.01) == 0
    with pytest.raises(ValueError):
        update_error({2: actual}, {3: (target, power)}, active, 0.01)


def test_paired_diagnostics_no_unknown_labels_as_success():
    c = profiles(True)[1]
    metric = dict(
        KL=0.01,
        CE_text=2.0,
        CE_answer=1.0,
        task_failure=0.3,
        gold_error=0.2,
        gold_recovered=0.15,
        gold_lost=0.1,
    )
    x = dict(
        id="a",
        domain="math",
        route=(2,),
        verified_positions=3,
        full=metric,
        short={**metric, "KL": 0.02},
        bypass={**metric, "KL": 0.05},
    )
    y = dict(
        id="b",
        domain="tool",
        route=(3, 4),
        verified_positions=0,
        full=metric,
        short={**metric, "KL": 0.07, "gold_error": 0},
        bypass={**metric, "KL": 0.06},
    )
    locked = copy.deepcopy(c)
    m = dev_metrics([x, y], c)
    assert m["dev/paired/within_limits"] == 0.5
    assert m["dev/verified_requests"] == 1 and m["dev/short/gold_error"] == 0.2
    assert m["dev/depth_23/bridge_delta_KL"] == pytest.approx(-0.03)
    assert m["dev/domain_tool/delta_KL"] == pytest.approx(0.06)
    assert c == locked
    with pytest.raises(ValueError):
        dev_metrics([x, x], c)
