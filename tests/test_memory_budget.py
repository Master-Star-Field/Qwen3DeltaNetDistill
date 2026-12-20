"""Configuration contract for the optional, smaller memory control."""

import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

from occ.evaluation import memory_experiment as experiment  # noqa: E402


@pytest.mark.parametrize(
    ("variant", "hidden", "width", "parameters", "recurrent", "state_size"),
    [
        ("stack3", 5896, 22, 5_000_276, 1_981_524, 1650),
        ("stack3_half", 3660, 11, 2_500_017, 626_097, 462),
    ],
)
def test_three_layer_reference_sizes(variant, hidden, width, parameters, recurrent, state_size):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model = experiment.MemoryModel(variant)
        assert model.input.out_features == hidden
        assert sum(p.numel() for p in model.parameters()) == parameters
        assert sum(p.numel() for p in model.core.parameters()) == recurrent
        _, states = model.core(torch.zeros(1, 1, hidden))
    assert len(states) == 3
    assert all(s.memory.shape == (1, width, width) for s in states)
    assert sum(s.memory.numel() + s.history.numel() for s in states) == state_size


@pytest.mark.parametrize("explicit", [False, True])
def test_half_budget_requires_explicit_selection(monkeypatch, tmp_path, explicit):
    seen = []

    def record(args, variant, task, seed, features, comet):
        seen.append(variant)
        return [], None

    args = ["pilot", "--smoke", "--device", "cpu", "--output", str(tmp_path / "out")]
    args.extend(["--tasks", "mqar", "--seeds", "17"])
    if explicit:
        args.extend(["--models", "stack3_half"])
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(experiment, "run", record)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    experiment.main()
    expected = (
        ["stack3_half"] if explicit else [v for v in experiment.VARIANTS if v != "stack3_half"]
    )
    assert seen == expected
