"""Deployment checks for batches on both sides of the attention threshold."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
from occ_distill.evaluation import package_io
from occ_distill.evaluation import fresh_ruler as f
from occ_distill.evaluation import batch_delivery as b


def model(name):
    opt = name == "Packed"
    layers = []
    for _ in range(8):
        attention = NS(
            config=NS(_attn_implementation=b.kv_layout.BATCHED_KEY if opt else "sdpa"),
            training=False,
        )
        if opt:
            attention.occ_prefill_routes = set()
        layers.append(NS(block_type="full_attention", self_attn=attention))
    engine = NS(
        model=NS(layers=layers),
        prefill_layout="batched" if opt else "standard",
        cache_quantum=2048,
        prefill_tokens=256,
    )

    def generate(prompts, budget, pad, eos):
        assert len(prompts) in (5, 10) and pad == 50 and eos == {51}
        if opt:
            for layer in layers:
                layer.self_attn.occ_prefill_routes.add(b.kv_layout.batched_route(len(prompts), 256))
        return [[13, 51] for _ in prompts]

    engine.generate = generate
    return engine


@pytest.fixture
def sample(monkeypatch):
    rows = [
        dict(id=str(n) + k + str(j), kind=k, budget=limit, context_length=n, targets=["13"])
        for n in f.LENGTHS
        for k, limit in f.BUDGETS.items()
        for j in range(10)
    ]
    monkeypatch.setattr(f, "ruler_prompt", lambda tk, row: [4, 5, 6, 7])
    tk = NS(pad_token_id=50, eos_token_id=51, decode=lambda x, skip_special_tokens: "13")
    return tk, rows


@pytest.mark.parametrize("name", b.ARMS)
def test_all_strata(sample, name):
    tk, rows = sample
    engine = model(name)
    records, log = b.evaluate(engine, tk, rows, name)
    assert f.measures(records)["overall"] == 1
    assert len(log) == 12 and all(len(r["layers"]) == 8 and r["batch"] == 10 for r in log)
    assert all(r["layers"] == ([["grouped"]] * 8 if name == "Packed" else [[]] * 8) for r in log)
    assert f.evaluate(engine, tk, rows) == records


@pytest.mark.parametrize("batch", [True, 5.0, 0, 1, 7, 9, 20])
def test_bad_width(sample, batch):
    tk, rows = sample
    with pytest.raises(ValueError):
        f.evaluate(model("OCC"), tk, rows, batch=batch)


def test_ten_is_not_used_for_other_exams(sample):
    tk, rows = sample
    with pytest.raises(ValueError):
        f.evaluate(model("OCC"), tk, rows, budget=24, batch=10)
    with pytest.raises(ValueError):
        f.evaluate(model("OCC"), tk, rows[:-1], batch=10)


@pytest.mark.parametrize(
    "bad",
    ["missing", "reused", "inactive", "mixed", "small", "dtype", "override", "training", "late"],
)
def test_negative_controls(sample, bad):
    tk, rows = sample
    engine = model("Packed")
    clear = engine.model.layers[0].self_attn
    if bad == "missing":
        engine.model.layers.pop()
    elif bad == "reused":
        engine.model.layers[0] = engine.model.layers[-1]
    elif bad == "inactive":
        engine.prefill_layout = "standard"
    elif bad == "mixed":
        rows[1], rows[10] = rows[10], rows[1]
    elif bad == "small":
        rows.pop()
    elif bad == "dtype":
        engine.cache_quantum = 128
    elif bad == "override":
        clear.config._attn_implementation = "sdpa"
    elif bad == "training":
        clear.training = True
    elif bad == "late":
        original = engine.generate
        seen = []

        def missed(*args):
            seq = original(*args)
            seen.append(1)
            if len(seen) == 12:
                clear.occ_prefill_routes.clear()
            return seq

        engine.generate = missed
    with pytest.raises(ValueError):
        b.evaluate(engine, tk, rows, "Packed")


def test_same_model_in_control(sample, monkeypatch):
    tk, _ = sample
    digest = "c" * 64
    meta = dict(cache="batched", tensor_sha256=digest, vocab=dict(pad=50, eos=51))
    before = deepcopy(meta)
    weights = object()

    def load(folder, key, *, verify_tensors):
        assert verify_tensors and key == "d" * 64
        return weights, meta

    def match(cfg, m):
        assert m == before

    monkeypatch.setattr(b.package_transfer, "match", match)
    monkeypatch.setattr(package_io, "load", load)
    monkeypatch.setattr(package_io, "runtime", lambda body, m: (body, m["cache"]))
    for label, mode in [("Loop", "native"), ("Packed", "batched")]:
        result, actual = b.load_engine(label, None, dict(deployment="d" * 64), tk)
        assert actual == digest and result == (weights, mode)
    assert meta == before
    with pytest.raises(ValueError):
        b.load_engine("Changed", None, {}, tk)
