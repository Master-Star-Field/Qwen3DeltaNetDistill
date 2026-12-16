import math
from pathlib import Path

import pytest
import torch

from occ_distill.training import gate_study as g


def test_protocol():
    assert g.PLAN == g.study.base.read(Path("configs/distillation/gate_study.json"))["gate_study"]


@pytest.mark.parametrize("kind", g.KINDS)
def test_erase_write_derivation(kind):
    torch.manual_seed(9)
    logits = torch.randn(11, 1)
    v = torch.randn(11, 4)
    old = torch.randn_like(v)
    e, w, d = g.coefficients(logits, kind, 0.15)
    effective = v * (w / e)
    torch.testing.assert_close(e * (effective - old), w * v - e * old)
    assert d == (math.exp(0.15) if kind == "decay" else 1)
    if kind == "write":
        torch.testing.assert_close(e, logits.sigmoid())
    if kind == "erase":
        torch.testing.assert_close(w, logits.sigmoid())
    a, b, c = g.coefficients(logits, kind, 0)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(a, logits.sigmoid())
    assert c == 1
