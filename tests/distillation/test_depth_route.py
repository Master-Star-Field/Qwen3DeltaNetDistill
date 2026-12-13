import json
from types import SimpleNamespace
from pathlib import Path

import pytest
from occ_distill.evaluation import depth_route as dr
from occ_distill.evaluation.loop_compare import validate

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def state(n):
    def data():
        return torch.zeros(n, 1, device=DEVICE)

    return SimpleNamespace(
        decode=False,
        offset=0,
        recurrent={i: data() for i in (24, 25, 26)},
        conv={i: data() for i in (24, 25, 26)},
    )


class Toy:
    layer_idx = 24
    input_mix = torch.tensor([0.05, -0.13], device=DEVICE)

    def __init__(self):
        self.visits = [0, 0, 0]

    def _iterate(self, h, depth, cache, valid, scan):
        self.visits[depth] += h.shape[0] * h.shape[1]
        y = []
        mem = cache.recurrent[24 + depth]
        old = cache.conv[24 + depth]
        for t in range(h.shape[1]):
            q = h[:, t]
            active = True if valid is None else valid[:, t : t + 1]
            step = q[:, :1] * active
            mem.mul_(0.5).add_(step + old * 0.2)
            old.copy_(step)
            y.append(q + mem * (0.19 + depth * 0.02))
        return torch.stack(y, dim=1)


@pytest.mark.parametrize("method", ["sequence", "token"])
def test_readonly_contract(method):
    src = Path(f"configs/distillation/{method}_depth.json")
    cfg = json.loads(src.read_text())
    assert validate(cfg) == json.loads(
        Path("configs/distillation/package_transfer.json").read_text()
    )
    for name, v in (
        ("calibration", "test"),
        ("prefix", 8),
        ("state", "always-update"),
        ("graph", True),
    ):
        with pytest.raises(ValueError):
            validate(dict(cfg, trial=dict(cfg["trial"], **{name: v})))


def test_gather_scatter_and_final_state():
    x = torch.tensor(
        [[0.0, 2.0, 4.0, 6.0], [1.0, 1.0, 3.0, 7.0], [0.0, 2.0, 5.0, 2.0]], device=DEVICE
    )[..., None]
    valid = x[..., 0] > 0
    skip = torch.tensor(
        [[False, True, False, True], [True] * 4, [False, False, True, False]], device=DEVICE
    )
    full = state(3)
    split = state(3)
    a, b = Toy(), Toy()
    y = dr.third(a, x, x * -5, full, valid, None, skip)
    ys = []
    for j in range(4):
        split.decode = True
        ys.append(
            dr.third(
                b,
                x[:, j : j + 1],
                x[:, j : j + 1] * -5,
                split,
                valid[:, j : j + 1],
                None,
                skip[:, j : j + 1],
            )
        )
    assert torch.equal(torch.cat(ys, 1), y)
    assert a.visits == b.visits == [0, 0, 3]
    assert torch.equal(y[skip], -5 * x[skip])
    assert torch.equal(full.conv[26], split.conv[26])
    assert torch.equal(full.recurrent[26], split.recurrent[26])
    assert torch.allclose(full.conv[26][:, 0], torch.tensor([4.0, 0.0, 2.0], device=DEVICE))
    assert torch.allclose(full.recurrent[26][:, 0], torch.tensor([4.0, 0.0, 3.4], device=DEVICE))


@pytest.mark.parametrize("method", ["sequence", "token"])
def test_chunk_and_causal_invariance(method):
    x = torch.linspace(-0.6, 2.0, 96, device=DEVICE).view(3, 32, 1)
    valid = (
        torch.arange(32, device=DEVICE)[None, :] >= torch.tensor([7, 2, 0], device=DEVICE)[:, None]
    )
    rule = dict(
        method=method,
        threshold=0.08 if method == "sequence" else -2.4,
        coefficient=[0.0, 0.0, 1.0, 0.0],
        bias=0.0,
    )

    def evaluate(chunk):
        c, g, cell = state(3), dr.Gate(rule, DEVICE), Toy()
        seq = []
        for a in range(0, 32, chunk):
            c.offset = a
            c.decode = chunk == 1 and a > 0
            seq.append(dr.routed(cell, x[:, a : a + chunk], c, valid[:, a : a + chunk], None, g))
        return torch.cat(seq, 1), c, g.summary()

    full, sa, stats = evaluate(32)
    assert int(valid.sum()) == stats["prefill_valid"]
    assert 0 <= stats["skip_fraction"] <= 1
    for chunk in (1, 5, 8):
        out, sb, _ = evaluate(chunk)
        torch.testing.assert_close(out[valid], full[valid])
        torch.testing.assert_close(sa.recurrent[26], sb.recurrent[26])
        torch.testing.assert_close(sa.conv[26], sb.conv[26])
    changed = x.clone()
    changed[:, 22:] += 20
    other = dr.routed(Toy(), changed, state(3), valid, None, dr.Gate(rule, DEVICE))
    torch.testing.assert_close(other[:, :22][valid[:, :22]], full[:, :22][valid[:, :22]])


def test_sequence_latches_on_valid_prefix_and_resets():
    x = torch.ones((2, 27, 1), device=DEVICE)
    v = torch.ones_like(x[:, :, 0], dtype=torch.bool)
    v[0, :3] = False
    y = x.clone()
    y[0, 19:] = 100.0
    y[1, :10] = 100.0
    g = dr.Gate(dict(method="sequence", threshold=0.1), DEVICE)
    c = state(2)
    d = g.choose(x, x, y, v, c)
    assert d[0].tolist() == [False] * 18 + [True] * 9 and not d[1].any()
    c.decode = True
    assert g.choose(x[:, :1], x[:, :1], y[:, :1], v[:, -1:], c).tolist() == [[True], [False]]
    c.decode = False
    assert not g.choose(x, x, x * 10, v, c).any()
    g.reset()
    with pytest.raises(ValueError):
        g.summary()


def test_endpoints_and_ridge():
    x = torch.randn(2, 21, 3, device=DEVICE)
    v = torch.ones(2, 21, device=DEVICE, dtype=torch.bool)
    c = state(2)
    cell = Toy()
    g = dr.Gate(dict(method="token", threshold=-1.0, coefficient=[0.0] * 4, bias=0.0), DEVICE)
    y = dr.routed(cell, x, c, v, None, g)
    direct = state(2)
    z = x
    for i in range(3):
        if i:
            z = torch.lerp(z, x, cell.input_mix[i - 1].tanh())
        z = cell._iterate(z, i, direct, v, None)
    torch.testing.assert_close(y, z)
    assert g.summary()["network_mean_visits"] == 3
    c = state(2)
    g.threshold = 1.0
    cell = Toy()
    dr.routed(cell, x, c, v, None, g)
    assert cell.visits == [42, 42, 0] and not c.recurrent[26].any()
    rows = []
    for _ in range(10):
        a = torch.randn(30, 4)
        b = torch.exp(a[:, 1] * 0.5)
        rows.append((b, a, b))
    for method in ("token", "sequence"):
        rule = dr.fit(rows, method)
        res = dr.assess(rows, rule)
        assert res["total"] == 300
        if method == "token":
            assert 92 <= res["skipped"] <= 103 and res["skip_mean_delta"] < res["keep_mean_delta"]
    with pytest.raises(ValueError):
        dr.fit(rows, "oracle")
