"""Offline checks for the CPU GGUF interventions. No model or network required."""

import sys
import json
from types import SimpleNamespace
from pathlib import Path
from collections import Counter

import pytest

np = pytest.importorskip("numpy")


@pytest.fixture(scope="module")
def cv():
    folder = Path(__file__).resolve().parents[2] / "scripts" / "distillation" / "gguf_cv"
    previous = list(sys.path)
    sys.path.insert(0, str(folder))
    try:
        import run
        import bank
        import panel
        import layout
        import paired
        import compare
        import kblocks
        import tracking
        import probe_cloud
        import weight_controls

        yield SimpleNamespace(
            run=run,
            bank=bank,
            panel=panel,
            layout=layout,
            tracking=tracking,
            paired=paired,
            kblocks=kblocks,
            weights=weight_controls,
            compare=compare,
            probe=probe_cloud,
        )
    finally:
        sys.path[:] = previous


def test_native_block_bytes_and_bf16(cv):
    m = cv.layout
    assert m.byte_count((256,), m.Q4) == 144
    assert m.byte_count((256,), m.Q6) == 210
    assert m.byte_count((2560, 248320), m.Q6) - m.byte_count((2560, 248320), m.Q4) == 163891200
    with pytest.raises(ValueError):
        m.byte_count((257,), m.Q4)
    np.testing.assert_array_equal(cv.bank.expanded(bytes.fromhex("803f00c00000")), [1.0, -2.0, 0.0])


def test_logprob_direction_and_order(cv):
    x = np.array([[0, 1, 2], [-1, 0, 1]], dtype="f")
    y = np.array([[2, -2, 3], [2, 4, 0]], dtype="f")
    assert cv.run.distance(x, x + 5)["kl"] == 0
    z = cv.run.distance(x, y)
    assert z["top_agree"] == 0.5
    p = np.exp(x.astype("d"))
    p /= p.sum(1, keepdims=True)
    q = np.exp(y.astype("d"))
    q /= q.sum(1, keepdims=True)
    assert z["kl"] == pytest.approx((p * np.log(p / q)).sum(1).mean())
    assert z["kl"] != pytest.approx(cv.run.distance(y, x)["kl"])
    assert cv.run.positions(19) == [3, 8, 13, 18]
    with pytest.raises(ValueError):
        cv.run.positions(3)
    assert cv.run.metrics(x, dict(choice_tokens=[1, 0], gold=1))["pred"] == 0


def test_split_order_and_input_validation(cv):
    fixtures = [("task", str(i), f"prompt{i}", ["no", "yes"], i % 2) for i in range(12)]
    assert cv.panel.arrange(fixtures) == cv.panel.arrange(reversed(fixtures))
    with pytest.raises(ValueError):
        cv.panel.arrange(fixtures + fixtures)
    with pytest.raises(ValueError):
        cv.panel.arrange([("task", "4", "text", ["x", "y"], 2)])


def approximate_source(m):
    # Reconstruct the shapes independently, with bookkeeping bytes for frozen weights.
    t = {}

    def add(name, dims, kind):
        t[name] = m.Tensor(name, dims, kind, 0)

    add("token_embd.weight", (2560, 248320), m.Q6)
    for i in range(32):
        hi = i < 4 or i >= 28 or (i - 4) % 3 == 2
        k = m.Q6 if hi else m.Q4
        add(f"blk.{i}.ffn_down.weight", (9216, 2560), k)
        add(f"blk.{i}.ffn_gate.weight", (2560, 9216), m.Q4)
        if i % 4 == 3:
            add(f"blk.{i}.attn_v.weight", (2560, 1024), k)
        else:
            add(f"blk.{i}.attn_qkv.weight", (2560, 8192), k)
            add(f"blk.{i}.ssm_out.weight", (4096, 2560), m.Q4)
    add("blk.32.aux", (74641408 // 8, 2), m.F32)
    rest = m.LIMIT - sum(item.size for item in t.values())
    add("fixed", (rest // (4 * 256), 256), m.F32)
    assert sum(item.size for item in t.values()) == m.LIMIT
    return SimpleNamespace(payload=m.LIMIT, tensors=t)


def test_flip_equal_bytes_per_family_and_no_mtp_leak(cv):
    m = cv.layout
    src = approximate_source(m)
    base, size = m.plan(src, "release")
    flip, other = m.plan(src, "flip")
    assert size == other == m.LIMIT
    assert sum(base[k] != v for k, v in flip.items()) == 64
    for family in ("attn_qkv", "attn_v", "ffn_down"):
        keys = [k for k, t in src.tensors.items() if t.family == family]
        assert Counter(base[k] for k in keys) == Counter(flip[k] for k in keys)
        assert all(base[k] != flip[k] for k in keys)
    for method, expected in {"qkv4": 12, "down4": 16, "v4": 4, "embed4": 1, "flat4": 33}.items():
        sel, _ = m.plan(src, method)
        assert sum(base[k] != v for k, v in sel.items()) == expected
    for method in ["text", "boost_out", "boost_qkv", "boost_down", "boost_gate"]:
        sel, payload = m.plan(src, method)
        assert payload <= m.LIMIT
        assert all(not key.startswith("blk.32.") for key in sel)
        assert all(kind >= base[key] for key, kind in sel.items())
    assert m.plan(src, "text")[1] == 2697836544


def test_seal_detects_changed_record(cv, tmp_path):
    p = tmp_path / "results.json"
    cv.tracking.write(p, {"score": 0.65})
    cv.tracking.seal(tmp_path)
    cv.tracking.verify(tmp_path)
    p.write_text(json.dumps({"score": 0.75}))
    with pytest.raises(ValueError):
        cv.tracking.verify(tmp_path)


def test_q4_unpack_signed_offset_and_high_scale_bits(cv):
    rng = np.random.default_rng(116)
    blocks = []
    decoded = []
    for _ in range(3):
        codes = rng.integers(0, 16, 256).tolist()
        scales = rng.integers(0, 64, 8).tolist()
        minimum = rng.integers(0, 64, 8).tolist()
        packed = bytearray(144)
        packed[:4] = np.array([0.125, 0.25], dtype="<f2").tobytes()
        for j in range(4):
            packed[4 + j] = scales[j] | ((scales[j + 4] >> 4) << 6)
            packed[8 + j] = minimum[j] | ((minimum[j + 4] >> 4) << 6)
            packed[12 + j] = (scales[j + 4] & 15) | ((minimum[j + 4] & 15) << 4)
        for j, x in enumerate(codes):
            packed[16 + j // 64 * 32 + j % 32] |= x << ((j // 32 % 2) * 4)
            decoded.append(0.125 * scales[j // 32] * x - 0.25 * minimum[j // 32])
        blocks.append(packed)
    np.testing.assert_array_equal(cv.kblocks.unpack(b"".join(blocks), 12), decoded)
    with pytest.raises(ValueError):
        cv.kblocks.unpack(b"bad", 12)


def test_q6_unpack_negative_scale_and_code_order(cv):
    rng = np.random.default_rng(421)
    codes = rng.integers(-32, 32, 256).tolist()
    scale = rng.integers(-128, 128, 16).tolist()
    b = bytearray(210)
    b[192:208] = bytes(x & 255 for x in scale)
    b[208:] = np.array([-0.125], dtype="<f2").tobytes()
    for j, value in enumerate(codes):
        v = value + 32
        b[j // 128 * 64 + j % 64] |= (v & 15) << (4 * (j // 64 % 2))
        b[128 + j // 128 * 32 + j % 32] |= (v >> 4) << (2 * (j // 32 % 4))
    expected = [-0.125 * scale[j // 16] * x for j, x in enumerate(codes)]
    np.testing.assert_array_equal(cv.kblocks.unpack(bytes(b), 14), expected)
    with pytest.raises(ValueError):
        cv.kblocks.unpack(b, 30)


def test_stratified_bootstrap_is_paired_by_question(cv):
    ref = [dict(uid=i, task=i // 3, gold=1, pred=int(i < 3), kl=i) for i in range(6)]
    cand = [dict(r, kl=r["kl"] + (1 if r["task"] else -2), pred=1) for r in ref]
    paired = cv.paired.Paired(ref, reps=500)
    np.testing.assert_allclose(paired.weights[:, :3].sum(1), 0.5)
    np.testing.assert_allclose(paired.weights[:, 3:].sum(1), 0.5)
    diff = paired.difference(cand, ref, ["kl"])["kl"]
    assert diff == pytest.approx(dict(delta=-0.5, low=-0.5, high=-0.5))
    assert paired.choices(cand, ref)["mcnemar_exact"] == 0.25
    assert paired.choices(ref, ref)["mcnemar_exact"] == 1
    assert paired.stability(cand, ref)["without_one_task"] == [1, -2]
    with pytest.raises(ValueError):
        paired.choices(cand, ref[::-1])
    with pytest.raises(ValueError):
        cv.paired.Paired(ref + ref)
    with pytest.raises(ValueError):
        paired.interval([0, 1, 2, 3, np.nan, 4])
    with pytest.raises(ValueError):
        paired.choices([dict(r, gold=0) for r in cand], ref)


def test_knapsack_by_tensor_is_exact_and_no_reuse(cv):
    cases = {"a": (6, 10.0), "b": (5, 8.0), "c": (5, 8.0), "d": (1, -1.0)}
    assert cv.weights.knapsack(cases, 10) == (10, 16.0, ("b", "c"))
    assert cv.weights.knapsack({"a": (2, 1.0)}, 15) == (2, 1.0, ("a",))
    assert cv.weights.knapsack(cases, 0) == (0, 0.0, ())
    with pytest.raises(ValueError):
        cv.weights.knapsack({"a": (0, 10.0)}, 0)


def test_row_validation_rejects_misaligned_prefix_or_nll(cv):
    q = dict(uid="x", task="y", gold=1, tokens=[77] * 17, n=2)
    t = dict(uid="x", task="y", gold=1, top=[1, 2, 3, 4], pred=1)
    r = dict(
        t,
        tokens=17,
        step=1,
        split="screen",
        positions=[3, 7, 11, 16],
        teacher=1,
        scores=[-1.0, 1.0],
        nll=float(np.log1p(np.exp(-2.0))),
        kl=0.0,
        kl_rows=[0.0] * 4,
        top_agree=1.0,
    )
    cv.compare.validate_rows("screen", [r], [q], [t], 1)
    assert r["accuracy"] == 100 and r["decision_agreement"] == 100
    for k, v in {
        "scores": [2.0, 1.0],
        "positions": [3, 7, 11, 15],
        "teacher": 0,
        "nll": 0.0,
        "kl": 1.0,
    }.items():
        with pytest.raises(ValueError):
            cv.compare.validate_rows("screen", [{**r, k: v}], [q], [t], 1)


def test_offline_probe_preserves_worker_and_timestamp(cv, tmp_path):
    job = "lm-mpi-job-" + "a" * 36
    worker = job + "-mpimaster-0"
    values = dict(
        job=job, host=worker, root="/test", total=200, used=130, free=60, size=30, time=100.0
    )
    (tmp_path / (worker + ".json")).write_text(json.dumps(values))
    p = cv.probe.probe(worker, "/test", tmp_path)
    assert p["checked_at"] == 100.0 and p["storage"]["partial"] and not p["scheduler"]["available"]
    with pytest.raises(ValueError):
        cv.probe.probe(worker, "/other", tmp_path)
    with pytest.raises(ValueError):
        cv.probe.probe("../test", "/test", tmp_path)


def test_candidate_b_equal_budget_controls_and_never_changing_tied_head_twice(cv):
    import candidate_plan as cp

    assert [cp.run_name(k) for k in cp.KEYS] == [f"annenkov_cv_{i}" for i in range(19, 33)]
    base = cp.schedule("B")
    assert Counter(base.values()) == {"W8": 49, "W6": 56}
    assert all(len(cp.schedule(k)) == 105 for k in cp.KEYS)

    def changed(t):
        return {k for k, v in cp.schedule(t).items() if base[k] != v}

    a, b = changed("Protect"), changed("ProtectFlip")
    assert changed("V16") == a & b
    assert changed("Down16") == a - b
    assert len(a) == len(b) == 12 and len(a & b) == 8
    assert len(changed("KM_core")) == 48 and changed("K6_vocab") == {cp.EMB}
    assert len(changed("KM_joint")) == 105
    assert cp.schedule("KM_joint")[cp.EMB] == "Q6_K"
    assert sum(t == "Q6_K" for t in cp.schedule("KM_attention").values()) == 8
    p = cp.schedule("KM_attention")
    q = cp.schedule("KM_flip")
    assert Counter(p.values()) == Counter(q.values()) and sum(p[n] != q[n] for n in p) == 16
    n = 8 * 2560 * 1024 + 4 * 2560 * 9216
    byte_difference = cp.bytes_for("BF16", n) - cp.bytes_for("W6", n)
    assert cv.layout.LIMIT - cp.BASE_SIZE - byte_difference == 768972


def test_candidate_mapping_matches_gguf_allocation(cv):
    import candidate_plan as cp
    from loop60 import GDN, ATTN

    gg = approximate_source(cv.layout)
    target = cp.schedule("KM_joint")
    for i in range(8):
        for key, fam in ATTN.items():
            name = f"blk.{4 * i + 3}.{fam}.weight"
            target_type = target[f"attention.{i}.{key}.weight"]
            ref = gg.tensors.get(name)
            assert target_type == (cv.layout.TYPE[ref.kind] if ref else "Q4_K")
        for key, fam in GDN.items():
            refs = [gg.tensors.get(f"blk.{4 * i + j}.{fam}.weight") for j in range(3)]
            high = any(t and t.kind == cv.layout.Q6 for t in refs)
            assert target[f"cells.{i}.projections.{key}.weight"] == ("Q6_K" if high else "Q4_K")


def test_candidate_interaction_cancels_independent_main_effects(cv):
    from candidate_effects import FIELDS, interaction_contrast

    arms = {
        tag: [dict(uid=i, task=i // 2, **{k: i + v for k in FIELDS}) for i in range(4)]
        for tag, v in (("B", 0), ("V16", 2), ("Down16", 3), ("Protect", 5))
    }
    stats = cv.paired.Paired(arms["B"], reps=200)
    assert interaction_contrast(stats, arms)["kl"] == dict(delta=0, low=0, high=0)
    for z in arms["Protect"]:
        z["kl"] -= 2
    assert interaction_contrast(stats, arms)["kl"] == dict(delta=-2, low=-2, high=-2)
    arms["Protect"].reverse()
    with pytest.raises(ValueError):
        interaction_contrast(stats, arms)


def test_frozen_student_scoring_uses_reference_and_answer_mask(cv, monkeypatch):
    """Tiny synthetic vocabulary; no model, CUDA or external logger."""
    torch = pytest.importorskip("torch")
    import candidate_transfer as ct

    monkeypatch.setattr(ct, "DEVICE", "cpu")
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        fake = SimpleNamespace(get_tensor=lambda key: torch.zeros(2560, dtype=torch.bfloat16))
        mats = SimpleNamespace(bf=fake, prev=fake)
        examples = []
        for part, count, expected in [("replay", 30, 1124), ("new", 60, 2561)]:
            length = expected // count + 1
            states = torch.zeros((count, length, 2560), dtype=torch.bfloat16)
            states[:, :, 0] = 1
            batch = []
            for i in range(count):
                n = expected // count + int(i < expected % count)
                batch.append(
                    dict(
                        id=i,
                        domain=str(i % 5),
                        positions=list(range(n)),
                        tokens=[1] + [0] * n,
                        prior={"NativeB": float(np.log(2.0))},
                    )
                )
            examples.append(dict(part=part, rows=batch, states=states))
        recorded = []
        logger = SimpleNamespace(
            log_metrics=lambda x, step: recorded.append(step), log_metric=lambda k, x, step: None
        )
        refs = {}
        head = torch.zeros(2, 2560, dtype=torch.bfloat16)
        raw = ct.score(mats, head, examples, logger, "NativeB", refs)
        assert all(r["kl"] == 0 and r["correct"] == 1 for r in raw["new"]["rows"])
        head[1, 0] = 0.1
        diff = ct.score(mats, head, examples, logger, "Protect", refs)
        assert all(
            r["kl"] > 0 and r["correct"] == 0 and r["match"] == 0 for r in diff["new"]["rows"]
        )
        assert recorded == [30, 90, 30, 90]
        assert sum(r["n_content"] for r in diff["new"]["rows"]) == 2561
    finally:
        torch.set_num_threads(original)


def test_gguf_byte_sensitivity_and_nonadditive_residual(cv):
    from gguf_effects import contrast, per_byte, cost_contrasts

    x = dict(delta=0.005, low=0.003, high=0.008)
    assert per_byte(x, 2_000_000) == pytest.approx(dict(delta=0.0025, low=0.0015, high=0.004))
    with pytest.raises(ValueError):
        per_byte(x, 0)
    data = {k: [dict(uid=i, task=i // 3, kl=i + k) for i in range(6)] for k in (0, 1, 2, 3, 7)}
    paired = cv.paired.Paired(data[0], reps=500)
    stats = cost_contrasts(paired, {5: data[0], 6: data[1], 7: data[3]}, {6: 500000, 7: 1000000})
    assert stats["intervals"][0]["delta"] == pytest.approx(-1)
    with pytest.raises(ValueError):
        cost_contrasts(paired, {5: data[0], 6: data[1]}, {6: 0})
    assert contrast(paired, data, 7, 0, [1, 2, 3]) == pytest.approx(dict(delta=1, low=1, high=1))
    with pytest.raises(ValueError):
        contrast(paired, data, 7, 0, [1, 1, 3])
    data[2].reverse()
    with pytest.raises(ValueError):
        contrast(paired, data, 7, 0, [1, 2, 3])


def test_fp32_aggregate_roundoff_cannot_hide_a_single_mismatch(cv):
    assert cv.compare.all_matched(float(np.nextafter(np.float32(1), np.float32(0))), 107)
    assert cv.compare.all_matched(1, 1)
    assert not cv.compare.all_matched(0.99999, 107)
    assert not cv.compare.all_matched(1, 0)
    assert not cv.compare.all_matched(float("nan"), 107)
    assert all(not cv.compare.all_matched((n - 1) / n, n) for n in range(1, 1125))


def test_conditional_kl_and_teacher_error_on_flip(cv):
    from gguf_effects import decisions

    ref = [dict(uid=i, task="x", scores=[0.0, 1.0], gold=i, pred=1) for i in (0, 1)]
    base = [dict(r, scores=[1.0, 0.0], pred=0) for r in ref]
    outcome = decisions(ref, base, ref)
    assert outcome["release"]["choice_kl"] > 0 and outcome["selected"]["choice_kl"] == 0
    assert [r["toward_teacher"] for r in outcome["flips"]] == [True, True]
    assert not outcome["flips"][0]["teacher_correct"] and outcome["flips"][0]["before_correct"]
    with pytest.raises(ValueError):
        decisions(ref, base, ref[::-1])


def test_selected_only_differing_tensor_is_retained(cv, tmp_path):
    import hashlib

    import cuda_run as cu

    gg = approximate_source(cv.layout)
    kinds, _ = cv.layout.plan(gg, "boost_qkv")
    changed = {n: k for n, k in kinds.items() if gg.tensors[n].kind != k}
    key = next(k for k in changed if "attn_v" in k)
    size = cv.layout.byte_count(gg.tensors[key].dims, changed[key])
    data = b"q" * size
    hashes = dict.fromkeys(changed, "a" * 64)
    hashes[key] = hashlib.sha256(data).hexdigest()
    local = dict(hashes)
    local[key] = "b" * 64

    def fake_read(fd, n, pos):
        assert fd == 7 and pos == 28 and n == size
        return data

    result = cu.retain_selected(
        "boost_qkv",
        gg,
        SimpleNamespace(fd=7),
        dict.fromkeys(changed, 28),
        hashes,
        local,
        tmp_path,
        fake_read,
    )
    assert set(result) == {key}
    assert (tmp_path / result[key]["file"]).read_bytes() == data
    assert (tmp_path / "selection-assets.json").is_file()
    with pytest.raises(ValueError):
        cu.retain_selected("flip", gg, None, {}, {}, {}, tmp_path)
    with pytest.raises(ValueError):
        cu.retain_selected("boost_qkv", gg, None, {}, hashes, local, tmp_path)


def test_rotary_module_uses_config_only_constructor(cv):
    from loop60 import rotary

    calls = []

    class ConfigOnly:
        def __init__(self, value):
            calls.append(value)

        def to(self, target):
            calls.append(target)
            return self

    config = object()
    stub = SimpleNamespace(Qwen3_5TextRotaryEmbedding=ConfigOnly)
    assert isinstance(rotary(stub, config, "cuda"), ConfigOnly)
    assert calls == [config, "cuda"]


def test_family_intervals_preserve_pairing_and_scope(cv):
    import sensitivity as se

    baseline = [dict(uid=i, task=i // 3, n=i + 1, kl=0.25) for i in range(6)]
    arm = [dict(q, kl=q["kl"] + j / 10) for j, q in enumerate(baseline)]
    same = [dict(q, kl=q["kl"] + 1) for q in baseline]
    paired = cv.paired.Paired(baseline, reps=2000)
    samples = dict(a=arm, b=baseline, c=same)
    intervals = se.simultaneous(paired, samples, [("a", "b"), ("b", "a"), ("c", "b")])
    a, b, c = intervals["intervals"]
    assert a["delta"] == pytest.approx(0.25)
    assert a["low"] == pytest.approx(-b["high"])
    assert a["low"] < a["delta"] < a["high"]
    assert c["high"] == c["low"] == 1
    assert se.weighted(arm, "kl") == pytest.approx(0.25 + 70 / 210)
    assert se.frontier(
        {"a": dict(kl=1, size=1), "b": dict(kl=2, size=1), "c": dict(kl=0.5, size=2)},
        ["size", "kl"],
    ) == ["a", "c"]
    with pytest.raises(ValueError):
        se.simultaneous(paired, samples, [("a", "b"), ("a", "b")])
    with pytest.raises(ValueError):
        se.simultaneous(paired, dict(a=arm[::-1], b=baseline), [("a", "b")])


def test_confirmation_limits_and_isolation(cv):
    import candidate_plan as cp
    import candidate_followup as follow

    assert [follow.run_name(t) for t in follow.ARMS] == [f"annenkov_cv_{j}" for j in range(33, 40)]
    for t in follow.ARMS[:5]:
        assert follow.schedule(t) == cp.schedule(t)
    v, both, combined = [follow.schedule(t) for t in follow.ARMS[4:]]
    out = {f"cells.{g}.projections.out_proj.weight" for g in range(8)}
    assert {k for k in both if v[k] != both[k]} == out
    assert all(both[k] == combined[k] == "BF16" for k in out)
    other = {k for k in combined if both[k] != combined[k]}
    assert len(other) == 48
    assert all(k.startswith("attention.") and not k.endswith("v_proj.weight") for k in other)
    assert Counter(combined.values()) == {"W8": 41, "Q6_K": 48, "BF16": 16}
    sizes = dict.fromkeys(follow.ARMS, cp.BASE_SIZE)
    sizes[cp.NATIVE] = cp.DIRECT
    sizes["V16_Out16_K6"] = 2770725940
    spec = follow.specification(sizes, "a" * 64)
    assert cv.layout.LIMIT - sizes["V16_Out16_K6"] == 1752012
    assert spec["configs"]["V16_Out16"]["control"] == "annenkov_cv_37"
    assert spec["configs"]["V16_Out16_K6"]["control"] == "annenkov_cv_38"
    assert not spec["configs"][cp.NATIVE]["eligible"]
    assert list(spec["domains"].values()) == [62] * 5
    assert spec["training_steps"] == 0 and len(spec["contrasts"]) == 5
    sizes["V16_Out16_K6"] = cv.layout.LIMIT + 1
    with pytest.raises(ValueError):
        follow.specification(sizes, "a" * 64)


def test_followup_multiturn_boundaries_and_answer_keys(cv):
    import hashlib

    from candidate_followup import spans

    ids = np.array([0, 5, 32, 248046, 6, 9, 248044], dtype="<u4")
    row = dict(
        n=7, a=[[2, 4], [5, 7]], verified=True, sha=hashlib.sha256(ids.tobytes()).hexdigest()
    )
    assert spans(row, ids) == [1, 2, 4, 5]
    choice = dict(row, a=[[2, 4]], choice=dict(all=[32, 33, 34], positive=[32]))
    assert spans(choice, ids) == [1, 2]
    with pytest.raises(ValueError):
        spans(dict(choice, choice=dict(all=[32, 33, 34], positive=[33])), ids)
    for invalid in ([[0, 4]], [[2, 4], [3, 7]], [[2, 5]], [[2, 9]]):
        with pytest.raises(ValueError):
            spans(dict(row, a=invalid), ids)
    with pytest.raises(ValueError):
        spans(row, ids + 1)


def test_confirmation_batches_right_padding_and_long_inputs(cv):
    import candidate_confirm as confirm

    def example(i, n):
        return dict(id=i, tokens=list(range(n)), positions=[n - 2])

    rows = [example(j, n) for j, n in enumerate([3, 5, 129, 512, 513, 1100, 3584, 3584])]
    groups = list(confirm.batches(rows))
    assert sorted(r["id"] for g in groups for r in g) == list(range(8))
    assert all(len(g) <= 8 and len(g) * max(len(r["tokens"]) for r in g) <= 4096 for g in groups)
    with pytest.raises(ValueError):
        list(confirm.batches(rows + [rows[0]]))
    with pytest.raises(ValueError):
        list(confirm.batches([example(7, 3585)]))
    pytest.importorskip("torch")
    group = next(confirm.groups(rows[:2], "cpu"))
    assert group["ids"].tolist() == [[0, 1, 0, 0], [0, 1, 2, 3]]
    assert group["valid"].sum(1).tolist() == [2, 4]
    assert group["mask"].sum(-1).tolist() == [[[1, 2, 2, 2]], [[1, 2, 3, 4]]]


def test_tiled_teacher_and_conditional_choice_scores(cv):
    import candidate_confirm as confirm

    torch = pytest.importorskip("torch")
    rows = [
        dict(
            id=2,
            domain="fact",
            tokens=[0, 1, 3],
            positions=[0, 1],
            choice=dict(all=[1, 2], positive=[1]),
        ),
        dict(id=1, domain="tool", tokens=[1, 0, 1, 2], positions=[0, 2], choice=None),
    ]
    states = torch.tensor([[1.0, 0.0], [1.0, 1.0], [2.0, -3.0], [0.0, 1.0]])
    w = torch.tensor([[-2.0, -3.0], [3.0, -2.0], [-1.0, 4.0], [1.0, 1.0]])
    ref = (states, w)
    same = confirm.score(rows, *ref, chunk=1)
    assert same["step"] == 2 and same["metrics"]["new/kl"] == 0
    assert same["metrics"]["new/choice_accuracy"] == 100
    assert same["metrics"]["new/choice_nll"] == pytest.approx(np.log1p(np.exp(-4.0)))
    change = w.flip(0)
    results = confirm.score(rows, states, change, ref, chunk=3)
    assert results["metrics"]["new/choice_accuracy"] == 0
    p = (states @ w.T).double().softmax(-1)
    q = (states @ change.T).double().softmax(-1)
    kl = (p * (p.log() - q.log())).sum(-1).mean().item()
    assert results["metrics"]["new/kl"] == pytest.approx(kl, abs=1e-6)
    assert results["metrics"] == pytest.approx(
        confirm.score(rows, states, change, ref, chunk=1)["metrics"]
    )
    with pytest.raises(ValueError):
        confirm.score(rows, states[:-1], w)
    wrong = dict(rows[0], choice=dict(all=[1, 2], positive=[2]))
    with pytest.raises(ValueError):
        confirm.score([wrong, rows[1]], *ref)
