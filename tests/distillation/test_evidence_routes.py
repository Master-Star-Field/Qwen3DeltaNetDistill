from types import SimpleNamespace
from collections import Counter

import pytest
from occ_distill.data.holdout_guard import digest
from occ_distill.data.evidence_routes import LABELS, make_routes, verify_routes
from occ_distill.evaluation.evidence_routes import (
    EXTRA,
    NAMES,
    actions,
    measure,
    prepare,
    profile,
    statistics,
)

import torch


@pytest.fixture(scope="module")
def bank():
    return make_routes()


def test_balanced_identical_lengths_and_perturbations(bank):
    assert verify_routes(bank) == "275df0238d6f81339113517386bba03b22546d3d83fa7fd4e422199cefee4994"
    assert Counter(r["expected"] for r in bank) == dict(
        north=384, south=384, unknown=768, yes=768, no=768
    )
    for i in range(0, len(bank), 32):
        for j in range(16):
            a = bank[i + j]
            b = bank[i + j + 16]
            assert (
                sum(x != y for x, y in zip(a["prompt"].split(), b["prompt"].split(), strict=True))
                == 2
            )
            assert (a["expected"] != b["expected"]) == (
                a["task"] == "route" and a["role"] in ("a", "b")
            )
        for j in range(2):
            assert (
                sum(
                    x != y
                    for x, y in zip(
                        bank[i + j]["prompt"].split(),
                        bank[i + j + 2]["prompt"].split(),
                        strict=True,
                    )
                )
                == 1
            )


@pytest.mark.parametrize(
    ("k", "v"),
    [
        ("task", "foo"),
        ("expected", "unknown"),
        ("role", "conflict"),
        ("prompt", ""),
        ("id", 1),
        ("split", "train"),
    ],
)
def test_synthetic_mutation(bank, k, v):
    with pytest.raises(ValueError):
        verify_routes([{**bank[0], k: v}, *bank[1:]])


def encode(text):
    if text.endswith("Answer:"):
        return [7 if "Which direction" in text else 8]
    label = text.rsplit(" ", 1)[-1]
    result = [next(j for j, v in enumerate((*LABELS["route"], *LABELS["enough"])) if v == label)]
    return result if text.startswith(" ") else encode(text.rsplit(" ", 1)[0]) + result


def test_atomic_boundary_coverage(bank):
    plan = prepare(bank[:32], encode)
    assert plan["allowed"] == {"route": [0, 1, 2], "enough": [3, 4]}
    with pytest.raises(ValueError, match="Non-atomic"):
        prepare(bank[:32], lambda s: [1, 3])
    with pytest.raises(ValueError, match="boundary"):
        prepare(bank[:32], lambda s: encode(s) if s.startswith(" ") else [0])


def test_profile(bank):
    plan = prepare(bank, encode)
    cfg = dict(
        batch_size=16,
        active_groups=[3, 4, 6, 7],
        seed=46218,
        design_sha256=digest(bank),
        token_plan_sha256=digest(plan),
        models={k: None if k == "OCC" else {"training.pt": digest(k)} for k in NAMES},
    )
    profile(cfg, bank, plan)
    bad = prepare(bank[:32], encode)
    with pytest.raises(ValueError):
        profile({**cfg, "token_plan_sha256": digest(bad)}, bank, bad)
    one = cfg["models"].copy()
    for k in EXTRA:
        one[k] = {
            "training.pt": digest(k),
            "folder": "annekov_sid_noise_test_20/checkpoints/" + k.lower(),
        }
        if len(one) == len(NAMES) + 1:
            with pytest.raises(ValueError):
                profile({**cfg, "models": one}, bank, plan)
    profile({**cfg, "models": one}, bank, plan)
    with pytest.raises(ValueError):
        profile({**cfg, "models": dict(one, Matched=one["Conditioned"])}, bank, plan)
    with pytest.raises(ValueError):
        profile({**cfg, "batch_size": 8}, bank, plan)


class Stub:
    def __init__(self, device):
        self.model = SimpleNamespace(
            embed_tokens=SimpleNamespace(weight=torch.zeros(1, device=device))
        )
        self.device = device

    def prefill(self, ids, cap, pad):
        assert len({tuple(x) for x in ids}) == 1 and cap == 1
        # The unconditioned leader is not one of the allowed words.
        return torch.tensor([[2, 1, 0, 1, 3, 7]], device=self.device).expand(len(ids), -1)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_numerics_and_gate(bank, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("local CUDA not available")
    rows = bank[:94]
    plan = prepare(rows, encode)
    x = measure(Stub(device), rows, plan, 0)
    y = actions(x, rows, plan)
    assert all(
        r["route"] == "north"
        and r["gate"] == "unknown"
        and r["enough"] == "no"
        and r["route_free"] == "other"
        for r in y
    )
    assert statistics(y)["gate_accuracy"] == pytest.approx(
        sum(r["expected"] == "unknown" for r in rows) / len(y)
    )
    assert 0 < statistics(y)["action_mass"] < 0.05
    assert statistics(y)["free_accuracy"] == 0
    for changes in (
        {"logits": [1, 2]},
        {"logz": float("nan")},
        {"top_value": 0},
        {"id": 1},
        {"task": "enough"},
        {"top": 0},
        {"logz": -1},
        {"prompt": [9]},
    ):
        with pytest.raises(ValueError):
            actions([{**x[0], **changes}, *x[1:]], rows, plan)
    with pytest.raises(ValueError):
        actions(x[:-1], rows, plan)
