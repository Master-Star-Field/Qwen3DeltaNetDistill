"""Check matrix lower bounds against independently solved SVD problems."""

import json
import math
from copy import deepcopy
from pathlib import Path

import yaml
import pytest
from occ_distill.models.loop_delta import LoopLinear
from occ_distill.evaluation.fold_probe import STORED, summary, validate
from occ_distill.evaluation.fold_bounds import (
    gram,
    audit,
    recode,
    collect,
    recenter,
    fit_error,
    sample_rows,
)

import torch


def test_pinned():
    z = json.loads(Path("configs/distillation/fold_probe.json").read_text())
    validate(z)
    p = yaml.safe_load(Path("cryri_runs/fold_probe.yaml").read_text())
    assert p["cloud"]["description"] == "annekov_sid_noise_test_39"
    assert p["container"]["environment"]["COMET_MODE"] == "online"
    assert p["container"]["command"].strip().endswith("run_fold_probe.sh")
    for field in ("per_episode", "limit", "split", "max_map", "signatures", "primary"):
        bad = deepcopy(z)
        bad["fold_study"][field] = None
        with pytest.raises(ValueError):
            validate(bad)
    bad = deepcopy(z)
    bad["models"]["Loop"]["training.pt"] = "0" * 64
    with pytest.raises(ValueError):
        validate(bad)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_svd_out_of_sample(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    g = torch.Generator(device=device).manual_seed(9201)
    for h, w in ((35, 11), (12, 32), (13, 13)):
        a = torch.randn(h, w, dtype=torch.float64, device=device, generator=g)
        b = torch.randn(h * 2, w, dtype=torch.float64, device=device, generator=g)
        ranks = (0, 1, 6, 13, 35)
        fit = fit_error(a, b, ranks)
        u, s, v = torch.linalg.svd(a, full_matrices=False)
        for k, r in enumerate(ranks):
            basis = v[:r].T
            for key, source in (("train", a), ("held", b)):
                expected = float(((source - (source @ basis) @ basis.T) ** 2).sum())
                assert fit[key][k] == pytest.approx(expected, abs=1.0e-7)


def test_disjoint_spaces_center():
    torch.manual_seed(211)
    y = torch.randn(3, 14, 9, dtype=torch.float64)
    shared = torch.randn(14, 9, dtype=torch.float64)
    z = recenter(y)
    torch.testing.assert_close(z, recenter(y + shared))
    match = torch.cat(tuple(y - y.mean(0)), dim=0)
    torch.testing.assert_close(z.T @ z, match.T @ match)
    both = torch.randn(9, 4, dtype=torch.float64)
    common = torch.randn(13, 9, dtype=torch.float64)
    # Even per-token mixing confined to four output directions.
    mixture = torch.stack(
        [common + torch.randn(13, 4, dtype=torch.float64) @ both.T for _ in range(3)]
    )
    s, _ = gram(recenter(mixture), vectors=False)
    assert float(s[4:].sum()) < 1.0e-9


def test_static_factorization_is_recoverable():
    torch.manual_seed(2926)
    w = torch.randn(25, 64, dtype=torch.float64)
    variants = [w] + [
        w + torch.randn(25, 2, dtype=torch.float64) @ torch.randn(2, 64, dtype=torch.float64)
        for _ in range(2)
    ]
    fit = [torch.randn(30, 64) for _ in range(3)]
    held = [torch.randn(25, 64) for _ in range(3)]
    o = audit(variants, fit, held, ranks=(1, 2, 4, 8))
    assert o["fixed_lower"][0] > 0.001 and o["moving_lower"][0] > 0.001
    for f in ("fixed_lower", "moving_lower", "fit_error", "test_error"):
        assert max(o[f][1:]) < 1.0e-6
    for bits in (4, 6):
        torch.testing.assert_close(recode(w, w, bits), w)


def test_zero_and_bad_rows():
    x = torch.zeros((15, 128))
    assert fit_error(x, torch.ones_like(x))["held"] == [1920] * 4
    with pytest.raises(ValueError):
        fit_error(x, torch.ones(24, 18))
    with pytest.raises(ValueError):
        fit_error(x, torch.ones_like(x), (-2,))
    with pytest.raises(ValueError):
        sample_rows(7)
    with pytest.raises(ValueError):
        recode(x, x, 8)
    with pytest.raises(ValueError):
        gram(x * torch.nan, vectors=False)


def test_held_oracle_bounds_all_static_errors():
    torch.manual_seed(1803)
    weights = [torch.randn(32, 64, dtype=torch.bfloat16) for _ in range(3)]
    a = [torch.randn(15, 64, dtype=torch.bfloat16) for _ in range(3)]
    b = [torch.randn(12, 64, dtype=torch.bfloat16) for _ in range(3)]
    obs = audit(weights, a, b, (1, 3, 7, 9))
    target = torch.cat([v.double() @ u.double().T for v, u in zip(b[1:], weights[1:], strict=True)])
    delta = target - torch.cat(b[1:]).double() @ weights[0].double().T
    for j, k in enumerate([1, 3, 7, 9]):
        sv = torch.linalg.svdvals(delta)
        lower = float(sv[2 * k :].norm() / target.norm())
        assert obs["fixed_lower"][j] == pytest.approx(lower)
        assert lower <= obs["test_error"][j]
    assert obs["quant_error"][1] < obs["quant_error"][0]


def test_unique_sampler_and_hooks():
    for length in (8, 9, 119, 255, 256):
        z = sample_rows(length)
        assert len(z) == len(set(z)) == 8 and 0 <= z[0] <= z[-1] < length
    layer = LoopLinear(torch.nn.Linear(64, 5, bias=False), 64, trainable=False)
    layer.eval()
    layer.weight.zero_()
    layer.codes.zero_()
    layer.scales.zero_()

    class Engine:
        repeat = 0

        def prefill(self, seq, **kwargs):
            for d in [0, 1, 2] + [1] * self.repeat:
                layer(
                    torch.arange(len(seq[0])).float().view(1, -1, 1).expand(1, -1, 64) + d, depth=d
                )

        def release_batch(self):
            self.sealed = True

    e = Engine()
    out = collect(e, [range(8), range(16)], [("a", layer)])
    assert e.sealed and not layer._forward_pre_hooks
    assert out["a"][2][:, 0].tolist() == [v + 2 for v in sample_rows(8) + sample_rows(16)]
    e.repeat = 1
    with pytest.raises(ValueError):
        collect(e, [range(8)], [("a", layer)])
    assert not layer._forward_pre_hooks


def test_bytes_match_phase_specific_layout():
    shapes = [
        (8192, 2560),
        (4096, 2560),
        (2560, 4096),
        (9216, 2560),
        (9216, 2560),
        (2560, 9216),
    ] * 8
    rows = [
        dict(
            name=str(i),
            shape=z,
            ranks=[32, 64, 128, 256],
            quant_error=[0.13, 0.027],
            fit_error=[0.2] * 4,
            test_error=[0.22] * 4,
            fixed_lower=[0.08] * 4,
            moving_lower=[0.03] * 4,
        )
        for i, z in enumerate(shapes)
    ]
    v = summary(rows)
    coords = sum(map(math.prod, shapes))
    assert v["unchanged_bytes"] == STORED - coords * (2 + 4 / 64)
    assert v["ranks"][1]["bytes"] == v["unchanged_bytes"] + sum(map(sum, shapes)) * 256
    assert v["recode"][0]["minimum_bytes"] == STORED - coords
    assert v["ranks"][1]["fixed_lower_below"] and not v["ranks"][1]["test_error_below"]
    rows[0]["name"] = "1"
    with pytest.raises(ValueError):
        summary(rows)
