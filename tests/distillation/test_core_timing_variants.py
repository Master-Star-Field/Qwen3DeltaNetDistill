"""Exercise the actual production profiles, not only synthetic model configurations."""

import json
from pathlib import Path

import pytest
from occ_distill.evaluation import core_latency as runner
from occ_distill.evaluation.transfer_suite import validate

COMMON = ("OCC", "Loop", "Packed")
RUNTIME = ("OCC", "Loop", "Tuned", "Packed")
SCHEDULE = {
    **{
        key: COMMON
        for key in (
            "compiled_transfer",
            "compiled_all",
            "vocab_transfer",
            "partition_transfer",
            "partition_all",
            "lowbit_transfer",
            "lowbit_all",
            "shared_transfer",
            "shared_vocab",
            "shared_split",
            "shared_split_vocab",
        )
    },
    **{key: RUNTIME for key in ("cache_trial", "cache_replay", "cache_batched", "full_w6")},
    "w8_attribution": ("OCC", "Direct", "Packed"),
    "core_transfer": ("Loop", "Packed"),
}
for name in ("joint_six", "matched_final", "shared_runtime", "cache_grouped"):
    if Path("configs/distillation", name + ".json").is_file():
        SCHEDULE[name] = RUNTIME


def profile(name):
    return json.loads(Path("configs/distillation", name + ".json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(SCHEDULE))
def test_sequence(name):
    cfg = profile(name)
    validate(cfg)
    labels = runner.timing_variants(cfg)
    assert labels == SCHEDULE[name]
    assert len(labels) == len(set(labels))
    rows = list(runner.plan([1] * 65536))
    assert len(rows) == 14
    assert {
        s for s in range(len(cfg["models"]) + 1, len(cfg["models"]) + 14 * len(labels) + 1)
    } == {
        len(cfg["models"]) + 14 * labels.index(m) + i
        for m in labels
        for i in range(1, len(rows) + 1)
    }


@pytest.mark.parametrize("name", ["shared_split", "shared_split_vocab"])
def test_split_has_teacher(name):
    cfg = profile(name)
    assert runner.timing_variants(cfg) == ("OCC", "Loop", "Packed")
    assert len(cfg["models"]) + 14 * len(runner.timing_variants(cfg)) == 45
    bad = profile(name)
    del bad["models"]["OCC"]
    with pytest.raises(ValueError):
        runner.timing_variants(bad)
    del cfg["acceleration"]
    with pytest.raises(ValueError):
        runner.timing_variants(cfg)


def test_reject_ordinary_profile():
    with pytest.raises(ValueError):
        runner.timing_variants({"models": {}})


@pytest.mark.parametrize("name", ["shared_split", "shared_split_vocab"])
def test_split_timing_driver(name, tmp_path, monkeypatch):
    """Run the entire driver, including all steps and the terminal event, with stub hardware."""
    import sys
    from types import SimpleNamespace

    from occ_distill.evaluation import shared_accel
    from occ_distill.runtime.io import atomic_json

    import torch

    root = tmp_path.resolve() / "worker"
    (root / "runs").mkdir(parents=True)
    (root / "data").mkdir()
    cfg = profile(name)
    folder = tmp_path.resolve() / cfg["models"]["Loop"]["folder"]
    folder.mkdir(parents=True)
    (root / "data/test.jsonl").write_text(json.dumps({"ids": [0] * 65536}) + "\n")
    (root / "runs/model-path.txt").write_text("unused")
    proof = {s: {"intervention": {"key": s}} for s in COMMON}
    atomic_json(root / "runs/probe-results.json", {"models": proof})

    def digest(path):
        if path.name == "test.jsonl":
            return cfg["evaluation_files"]["data/test.jsonl"]
        assert path.parent == folder
        return cfg["models"]["Loop"][path.name]

    monkeypatch.setattr(runner, "sha256", digest)
    monkeypatch.setattr(runner, "ROOT", root)
    monkeypatch.setattr(runner, "memory", lambda obj: 17)
    monkeypatch.setattr(torch, "manual_seed", lambda *a: None)
    monkeypatch.setattr(torch, "set_num_threads", lambda *a: None)
    for k in (
        "empty_cache",
        "memory_allocated",
        "reset_peak_memory_stats",
        "max_memory_allocated",
        "get_device_name",
    ):
        monkeypatch.setattr(torch.cuda, k, lambda: 0)
    applied = []
    closed = []
    emissions = []
    logs = []

    def engine(directory, **kwargs):
        assert directory == root
        assert kwargs == ({} if len(applied) == 0 else {"group": "Full", "checkpoint": folder})
        return SimpleNamespace(model=torch.nn.Identity(), close=lambda: closed.append(True))

    def measure(obj, prompts, tokenizer, count, repeats):
        assert count in (256, 2048)
        return dict(
            finite_final_logits=True,
            batch_released_before_reset=True,
            scenario_peak_allocated_bytes=1,
            decode_tokens_per_second=1.0,
        )

    def apply(model, profile, label, prior):
        assert label == prior["key"]
        applied.append(label)

    monkeypatch.setitem(
        sys.modules, "occ_distill.evaluation.engine", SimpleNamespace(Engine=engine)
    )
    monkeypatch.setitem(
        sys.modules, "occ_distill.evaluation.latency", SimpleNamespace(measure=measure)
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: 1)),
    )
    monkeypatch.setattr(shared_accel, "apply", apply)
    monkeypatch.setattr(runner.tracking, "log", logs.append)
    monkeypatch.setattr(runner, "emit", lambda kind, **data: emissions.append((kind, data)))
    with pytest.raises(ValueError, match="Wrong pairing"):
        runner.run(cfg, "Tuned")
    for label in COMMON:
        runner.run(cfg, label)
        output = json.loads((root / f"runs/throughput-{label}.json").read_text())
        assert len(output["rows"]) == 14 and output["model"] == label
    assert applied == list(COMMON) and closed == [True] * 3
    assert [r["step"] for r in logs] == list(range(4, 46))
    assert emissions[-1] == ("probe_complete", dict(step=45, models=3, examples=2160))
