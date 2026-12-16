import json
from copy import deepcopy
from pathlib import Path

import pytest
from occ_distill.models.tied_vocab import SHAPE, SAVING, FrozenVocabulary
from occ_distill.evaluation.vocab_export import (
    TOLERANCE,
    CONTROL_BYTES,
    distortion,
    export_vocab,
    verify_logits,
    validate_vocab,
)
from occ_distill.evaluation.transfer_suite import validate, export_model
from occ_distill.evaluation.fixed_partition import SHAPES

import torch


def setup():
    cfg = json.loads(Path("configs/distillation/compiled_all.json").read_text())
    layout = [
        dict(key=[batch, n, k, 64], selected="native")
        for n, k in sorted(SHAPES)
        for batch in (1, 8, 32)
    ]
    cfg["vocabulary"] = dict(
        profile="tied_w8",
        mode="symmetric_group64",
        shape=list(SHAPE),
        tolerance=TOLERANCE,
        origin=29,
        groups=8,
        baseline_sha256="1" * 64,
        offsets_sha256="2" * 64,
        layout=layout,
    )
    return cfg


def test_replay_profile():
    cfg = setup()
    validate_vocab(cfg)
    assert validate(cfg) == {}
    assert CONTROL_BYTES - SAVING == 5118523680
    with pytest.raises(ValueError, match="named export"):
        export_model(None, cfg)
    with pytest.raises(ValueError, match="original teacher"):
        export_vocab(None, cfg, "OCC")
    with pytest.raises(ValueError):
        validate(dict(cfg, active_groups=[3, 4, 6, 7]))
    with pytest.raises(ValueError):
        validate(dict(cfg, compression=dict(Packed="joint_lowbits")))
    with pytest.raises(ValueError):
        validate(dict(cfg, calibration={}))
    with pytest.raises(ValueError):
        validate(dict(cfg, teacher_config_sha256="0" * 64))
    for k, bad in [
        ("origin", 28),
        ("shape", [248320, 1024]),
        ("profile", "unknown"),
        ("groups", 4),
        ("mode", "affine"),
        ("layout", cfg["vocabulary"]["layout"][1:]),
        ("tolerance", 1.0),
        ("baseline_sha256", "xx"),
        ("offsets_sha256", "0" * 63),
    ]:
        other = deepcopy(cfg)
        other["vocabulary"][k] = bad
        with pytest.raises(ValueError):
            validate(other)


def test_wrong_parent_stops_before_reading_any_scores(monkeypatch):
    cfg = setup()
    v = cfg["vocabulary"]
    good = dict(
        after=CONTROL_BYTES,
        core_sha256=v["baseline_sha256"],
        offsets_sha256=v["offsets_sha256"],
        layout=v["layout"],
    )

    def change(**kwargs):
        def fake(model, *, active, layout):
            assert active == list(range(8)) and layout == good["layout"]
            return dict(good, **kwargs)

        monkeypatch.setattr("occ_distill.evaluation.vocab_export.compile_export", fake)

    change()
    x = export_vocab(None, cfg, "Loop")
    assert x["treatment"] == "compiled_control"
    assert export_vocab(None, cfg, "Loop", x) == x
    with pytest.raises(ValueError, match="across suites"):
        export_vocab(None, cfg, "Loop", dict(x, after=1))
    for k, bad in [
        ("layout", []),
        ("core_sha256", "c" * 64),
        ("offsets_sha256", "b" * 64),
        ("after", 1),
    ]:
        change(**{k: bad})
        with pytest.raises(ValueError, match="Pre-table"):
            export_vocab(None, cfg, "Packed")


def test_kernel_tolerance_and_quantization_residual():
    x = torch.eye(16)
    assert verify_logits(x, x) == 0
    assert 0 < verify_logits(x * 1.001, x) < TOLERANCE
    for v in (x * 1.004, x[0], x.float() * float("nan"), x.double(), x[:, :4]):
        with pytest.raises(ValueError):
            verify_logits(v, x)
    src = torch.nn.Embedding(71, 256, dtype=torch.bfloat16).eval().requires_grad_(False)
    t = FrozenVocabulary(src)
    d = distortion(src, t)
    assert 0 < d["error"] <= d["absmax"] < d["energy"] * 0.00025
    t.bank.fill_(1)
    with pytest.raises(ValueError, match="regression"):
        distortion(src, t)


def test_route_has_paired_benchmarks_and_timing():
    runner = Path("scripts/distillation/run_paired_transfer.sh").read_text()
    assert runner.count("== vocab_transfer") == 2
    assert runner.index("transfer_suite") < runner.index("core_latency")
