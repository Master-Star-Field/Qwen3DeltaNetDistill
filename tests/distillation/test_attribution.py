import runpy
from copy import deepcopy
from pathlib import Path

import pytest
from occ_distill.evaluation import attribution as a
from occ_distill.evaluation import transfer_suite
from occ_distill.models.plain_int8 import PlainProjection, encode_three
from occ_distill.models.tied_vocab import fit
from occ_distill.models.loop_compiled import fit_visits, materialize
from occ_distill.models.loop_core_int8 import RATIOS

import torch

REPO = Path(__file__).resolve().parents[2]


def profile():
    return a.read(REPO / "configs/distillation/w8_attribution.json")


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA absent")
        ),
    ],
)
def test_direct_scales_and_shared_fit_frozen(device):
    g = torch.Generator(device=device).manual_seed(4820)
    x = torch.randn(3, 131, 128, device=device, generator=g).bfloat16()
    x[1] *= 0.47
    x[2] *= 1.84
    x[:, 1, 64:] = 0
    x[:, 0, 5] = torch.tensor([-0.2, 0.5, 0.75], device=device)
    orig = x.clone()
    for common in (False, True):
        codes, steps = encode_three(x, common=common)
        assert torch.equal(x, orig)
        assert codes.shape == x.shape and codes.dtype == torch.int8
        assert steps.dtype == torch.bfloat16 and steps.shape == (1 if common else 3, 131, 2)
        assert not steps[:, 1, 1].any()
        assert codes[:, 0, 5].unique().numel() == 3
        assert codes.nbytes + steps.nbytes == 131 * 2 * (194 if common else 198)
        for j in range(3):
            step = steps[0 if common else j]
            if not common:
                q, w = fit(x[j])
                assert torch.equal(q, codes[j]) and torch.equal(w, step)
            p = PlainProjection(codes[j], step)
            z = torch.randn(2, 3, 128, device=device, dtype=torch.bfloat16, generator=g)
            expected = torch.nn.functional.linear(z, materialize(codes[j], step))
            assert torch.equal(p(z), expected)
            with pytest.raises(ValueError):
                p(z.requires_grad_())
            with pytest.raises(ValueError):
                p.train()(z.detach())
        if common:
            for i, k in [(1, 1), (129, 0), (0, 1), (130, 0)]:
                ref = x[:, i, k * 64 : k * 64 + 64].float()
                radius = ref.abs().max() / 127

                def score(scale, ref=ref):
                    q = (ref / scale.float().clamp_min(1.0e-30)).round().clamp(-127, 127)
                    return ((q * scale).bfloat16().float() - ref).square().sum()

                best = min(score((radius * f).bfloat16()) for f in RATIOS)
                assert abs(float(score(steps[0, i, k]) - best)) < 1e-6
    # Compare staged and direct fitting when targets are exactly equal.
    y = torch.zeros((3, 7, 128), device=device, dtype=torch.bfloat16)
    y[1:].copy_(torch.randint(-127, 128, y[1:].shape, generator=g, device=device).bfloat16())
    q0, s0 = fit_visits(
        y[0], y[1:].to(torch.int8), torch.ones(2, 7, 2, dtype=torch.bfloat16, device=device)
    )
    q1, s1 = encode_three(y, common=True)
    assert torch.equal(q0, q1) and torch.equal(s0, s1[0])


def test_reject_invalid_rounding_inputs():
    w = torch.ones(3, 2, 64, dtype=torch.bfloat16)
    for x in [w.float(), w[:2], w[:, :, :63], w * torch.nan, w[:, :0], w.clone().requires_grad_()]:
        with pytest.raises(ValueError):
            encode_three(x, common=True)
    with pytest.raises(ValueError):
        encode_three(w, common=1)
    for q, s in [
        (w[0], w[0]),
        (w[0].to(torch.int8), w[0]),
        (w[0].to(torch.int8), w[0, :, :1].float()),
    ]:
        with pytest.raises(ValueError):
            PlainProjection(q, s)


def test_pinned_design_and_configuration(tmp_path, monkeypatch):
    cfg = profile()
    assert a.validate(cfg) == transfer_suite.validate(cfg) == {}
    assert a.SIZES["OCC"] - a.SIZES["Direct"] == 2705326080 * 62 // 64
    assert a.SIZES["Direct"] - a.SIZES["Common"] == 901775360 * 4 // 64
    assert a.SIZES["Init"] == a.SIZES["Packed"] == a.SIZES["Common"] + 32
    assert len(a.LABELS) + len(a.MEASURE) * 14 == 48
    for extra in ("runtime", "unseen", "selection", "vocabulary", "calibration", "prefix_study"):
        with pytest.raises(ValueError):
            transfer_suite.validate(dict(cfg, **{extra: {}}))
    for op in [
        lambda x: x["models"].update(Direct=x["models"]["Loop"]),
        lambda x: x["frozen"]["receipt"].update(core_sha256="b" * 64),
        lambda x: x["frozen"].update(config_sha256="3" * 64),
        lambda x: x.update(compression={}),
        lambda x: x["models"].pop("Init"),
        lambda x: x["models"]["Loop"].update(folder="other"),
        lambda x: x["attribution"].update(cache="prefix"),
        lambda x: x["attribution"].update(timing=["OCC", "Packed"]),
        lambda x: x["controls"].update(Init="initialize"),
    ]:
        other = deepcopy(cfg)
        op(other)
        with pytest.raises(ValueError):
            transfer_suite.validate(other)
    monkeypatch.setattr(a.frozen_student, "source_profile", lambda cfg, s: None)
    monkeypatch.setattr(a, "identities", lambda cfg, s: dict(OCC=None, Loop=s))
    paths = transfer_suite.study_identities(cfg, tmp_path)
    assert list(paths) == a.LABELS
    assert list(paths.values()) == [None] * 3 + [tmp_path] * 3
    monkeypatch.setattr(
        transfer_suite,
        "read",
        lambda path: dict(
            active_groups=list(range(8)),
            variant="loop_delta",
            schedules={str(i): [0, 1, 2] for i in range(8)},
        ),
    )
    transfer_suite.verify_lineage(cfg, paths)
    for key in ["Common", "Direct"]:
        with pytest.raises(ValueError):
            transfer_suite.verify_lineage(cfg, dict(paths, **{key: tmp_path}))


def test_all_arms_and_no_silent_repacking(monkeypatch):
    cfg = profile()
    pin = cfg["frozen"]["receipt"]
    seen = []

    def mock(model, layout, *, common):
        assert layout == pin["layout"]
        seen.append((model, common))
        return dict(matrices=144, max_error=0.001, sha256="8" * 64, common=common)

    monkeypatch.setattr(a, "memory", lambda m: a.SIZES[m])
    monkeypatch.setattr(a, "quantize_teacher", mock)
    monkeypatch.setattr(a, "offset_digest", lambda model: pin["offsets_sha256"])
    monkeypatch.setattr(a.frozen_student, "replay", lambda m, cfg: pin)
    for k in ("OCC", "Direct", "Common", "Loop", "Packed"):
        first = a.apply(k, cfg, k)
        assert first == a.apply(k, cfg, k, first)
        with pytest.raises(ValueError):
            a.apply(k, cfg, k, dict(first, after=0))
        if k in ("Direct", "Common"):
            first["receipt"]["sha256"] = "9" * 64
            with pytest.raises(ValueError):
                a.apply(k, cfg, k, first)
    assert all((name == "Common") == flag for name, flag in seen)
    w = runpy.run_path(str(REPO / "scripts/distillation/wrr_quality_gate.py"))["contrasts"]
    monkeypatch.setitem(w.__globals__, "evaluate", lambda *args, **kw: [])
    rows = w(None, a.LABELS)
    assert len(rows) == 11
    assert {
        "Direct-Common",
        "Common-Init",
        "Init-Packed",
        "Loop-Packed",
        "Direct-Packed",
        "Common-Packed",
    } <= set(rows)
