import json
from copy import deepcopy
from pathlib import Path

import pytest
from occ_distill.evaluation import unseen_final, unseen_probe
from occ_distill.evaluation import full_w6_export as w
from occ_distill.evaluation import unseen_supplement as s


def profile(name):
    return json.loads(Path("configs/distillation", name + ".json").read_text(encoding="utf-8"))


def example(secondary=True):
    cfg = profile("unseen_probe")
    core = profile("full_w6")["frozen"]
    models = {"Prefix": core}
    if secondary:
        sig = dict(raw_sha256="7" * 64, weights_sha256="8" * 64, plan_sha256=w.PLAN)
        receipt = w.combined(deepcopy(core["receipt"]), sig)
        models["Six"] = dict(origin=58, config_sha256="a" * 64, receipt=receipt)
    cfg.update(
        controls={},
        unseen=deepcopy(s.TARGET),
        supplement=dict(plan="e" * 64, seal="c" * 64, cache="prefix_arena", weights=models),
    )
    return cfg


@pytest.mark.parametrize("secondary", [True, False])
def test_supplement_only(secondary):
    cfg = example(secondary)
    assert s.validate(cfg) == (("OCC", "Prefix", "Six") if secondary else ("OCC", "Prefix"))
    with pytest.raises(ValueError):
        unseen_probe.validate(cfg)
    # A and B have separate preflight gates and cannot replay a C profile.
    with pytest.raises((KeyError, ValueError)):
        unseen_final.validate(cfg)


@pytest.mark.parametrize(
    "path,value",
    [
        (("unseen", "arm"), "B"),
        (("unseen", "unique"), 255),
        (("unseen", "batch"), 32),
        (("unseen", "layout_sha256"), "b" * 64),
        (("unseen", "labels"), [1, 2, 3, 4, 5]),
        (("supplement", "cache"), "native"),
        (("supplement", "plan"), "bad"),
        (("supplement", "seal"), ""),
        (("supplement", "weights", "Six", "receipt", "parent", "offsets"), "e" * 64),
        (("supplement", "weights", "Prefix", "receipt", "table_sha256"), "0" * 64),
        (("supplement", "weights", "Six", "origin"), 44),
        (("seed",), 2),
        (("selection",), {}),
        (("compression",), {}),
        (("vocabulary",), {}),
        (("models", "Loop", "training.pt"), "5" * 64),
    ],
)
def test_reject_mutations(path, value):
    a = example()
    o = a
    for p in path[:-1]:
        o = o[p]
    o[path[-1]] = value
    with pytest.raises((KeyError, ValueError)):
        s.validate(a)


def samples(width):
    return [dict(ids=[0] * width, view=j) for _ in range(128) for j in (0, 1)]


def test_count_history_readback():
    assert s.exposure(samples(256)) == dict(blocks=0, requests=0, valid_requests=0, valid_tokens=0)
    assert s.exposure(samples(512)) == dict(
        blocks=16, requests=256, valid_requests=256, valid_tokens=65536
    )
    x = samples(3)
    x[0]["ids"] = [0] * 400
    x[2]["ids"] = [0] * 145
    assert s.exposure(x) == dict(blocks=1, requests=16, valid_requests=2, valid_tokens=257)


@pytest.mark.parametrize("kind", ["width", "chunk", "n", "order", "empty"])
def test_invalid_layout(kind):
    x = samples(513 if kind == "width" else (0 if kind == "empty" else 1))
    if kind == "n":
        x.pop()
    if kind == "order":
        x[0]["view"] = 1
    with pytest.raises(ValueError):
        s.exposure(x, 128 if kind == "chunk" else 256)
