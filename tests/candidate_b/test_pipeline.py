"""Exercise real Qwen decoder/cache plumbing at width 32 with a tiny CPU scan stub.

No assets are read. Some tests update tiny in-memory student weights only.
The stub cannot establish CUDA kernel parity or training speed.
"""

import copy
import importlib
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from occ_distill.candidate_b import engine, model
from occ_distill.candidate_b.protocol import config
from occ_distill.models.loop_delta import PROJECTIONS
from occ_distill.models.rank_loop import Moments
from occ_distill.models.skip_rank import Predict


def scan(q, k, v, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel):
    assert use_qk_l2norm_in_kernel and output_final_state
    d = k.shape[-1]
    assert k.shape == q.shape == v.shape
    z = v.float() * beta.float().unsqueeze(-1)
    z = z + q.float() * g.float().sigmoid().unsqueeze(-1)
    m = k.float().unsqueeze(-1) * z.unsqueeze(-2)
    scores = m.cumsum(1)
    if initial_state is not None:
        scores = scores + initial_state[:, None]
    return (q.float().unsqueeze(-2) @ scores).squeeze(-2).to(v.dtype) / d, scores[:, -1]


@pytest.fixture
def blocks(monkeypatch):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    import occ_distill.models as package

    mod = ModuleType("fla.ops.gated_delta_rule")
    mod.chunk_gated_delta_rule = scan
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    name = "occ_distill.models.blocks"
    old = sys.modules.pop(name, None)
    prev = getattr(package, "blocks", None)
    try:
        b = importlib.import_module(name)
        cfg = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=32,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            tie_word_embeddings=True,
            full_attention_interval=4,
            attn_output_gate=True,
            attention_bias=False,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000,
                "mrope_section": [2, 3, 3],
                "partial_rotary_factor": 1.0,
            },
        )
        cfg._attn_implementation = "sdpa"
        torch.manual_seed(10)
        teacher = Qwen3_5TextModel(cfg).bfloat16().requires_grad_(False).eval()
        b.patch_gdn(teacher)
        monkeypatch.setattr(
            model,
            "DIMS",
            tuple(tuple(teacher.layers[0].get_submodule(k).weight.shape) for k in PROJECTIONS),
        )
        monkeypatch.setattr(model, "RANKS", (32,) * 6)
        monkeypatch.setattr(
            engine, "amp", lambda device: torch.autocast("cpu", dtype=torch.bfloat16)
        )
        yield b, teacher
    finally:
        sys.modules.pop(name, None)
        if old is not None:
            sys.modules[name] = old
        if prev is not None:
            package.blocks = prev
        elif hasattr(package, "blocks"):
            del package.blocks


def small(teacher, raw_moments):
    s = model.Student.__new__(model.Student)
    nn.Module.__init__(s)
    s.embedding = copy.deepcopy(teacher.embed_tokens)
    s.norm = copy.deepcopy(teacher.norm)
    s.cells = nn.ModuleList(
        model.LoopCell(teacher.layers[g * 4 : g * 4 + 3], g, raw_moments, 91) for g in range(8)
    )
    s.attention = nn.ModuleList(copy.deepcopy(teacher.layers[g * 4 + 3]) for g in range(8))
    s.bridge = nn.ModuleDict({str(g): Predict(32, 8, "state") for g in model.ELIGIBLE})
    return s.float().requires_grad_(True)


class Fixtures:
    @staticmethod
    def tokens(r):
        return np.asarray(r["values"], dtype=np.int64)


def test_b_plus_curriculum_and_matched_identity_probe(blocks, tmp_path):
    from occ_distill.candidate_b.protocol import read
    from occ_distill.candidate_b.study import profiles
    from occ_distill.candidate_b.train import validate_dev

    b, teacher = blocks
    c = profiles(True)[1]
    c.update(chunk_tokens=4, eval_chunk=4, dev_per_domain=1)
    r = dict(values=[10, 2, 3, 4, 5, 6, 7, 8, 9], n=9, a=[[6, 9]], verified=True, sha="abc")
    unit = dict(step=1600, domain="math", rows=[r], partition="train")
    corpus = Fixtures()
    state = b.State()
    with Moments(teacher) as stats:
        for part in engine.collate(corpus, [r], "cpu", 4):
            engine.teacher_step(teacher, state, part)
    s = small(teacher, stats)
    opt = engine.optimizer(s, c)
    with pytest.raises(ValueError, match="curriculum"):
        engine.update(teacher, s, opt, corpus, unit, c, (2,))
    first = engine.update(teacher, s, opt, corpus, unit, c, ())
    assert first["visits"] == 24 and first["short_weight"] == 0
    assert not any(key.startswith("short/") for key in first)
    assert s.bridge["2"].diagonal.grad is None
    assert first["full/objective"] == first["loss"]
    unit["step"] = 1601
    with pytest.raises(ValueError, match="curriculum"):
        engine.update(teacher, s, opt, corpus, unit, c, ())
    for step, mask, alpha in [(1601, (2, 4), 0.1), (2400, (2,), 0.5), (8000, (2, 5, 6), 0.5)]:
        unit["step"] = step
        vals = engine.update(teacher, s, opt, corpus, unit, c, mask)
        assert vals["short_weight"] == pytest.approx(alpha)
        assert vals["verified_positions"] == 3
        assert vals["short/bridge_update"] > 0 and vals["visits"] == 24 - len(mask)
        assert vals["loss"] == pytest.approx(
            (vals["full/objective"] + alpha * vals["short/objective"]) / (1 + alpha)
        )
        assert np.isfinite(list(vals.values())).all()
        for group in model.ELIGIBLE:
            assert (s.bridge[str(group)].diagonal.grad is not None) == (group in mask)
        assert s.bridge["2"].right.weight.grad.abs().sum() > 0
        assert not any(p.grad is not None for p in teacher.parameters())
    unit["partition"] = "dev"
    corpus.units = {"dev": [unit]}
    report = tmp_path / "trace.json"
    m = validate_dev(teacher, s, corpus, c, output=report)
    stored = read(report)
    assert stored["metrics"] == m and len(stored["rows"]) == 1
    row = stored["rows"][0]
    assert row["route"] == [2] and row["id"] == "abc"
    assert row["short"]["KL"] - row["bypass"]["KL"] == pytest.approx(
        m["dev/paired/bridge_delta_KL"]
    )
    # With the learned update zeroed, recovery and the control execute identical operations.
    with torch.no_grad():
        for p in s.bridge["2"].parameters():
            p.zero_()
    _, scores = engine.measure(teacher, s, corpus, unit, c, [(), (2,)], compare_bridge=True)
    assert scores[(2,)] == scores["bypass"]
    for split in ("train", "router_fit", "calibration", "independent"):
        with pytest.raises(ValueError):
            engine.measure(
                teacher, s, corpus, {**unit, "partition": split}, c, [(), (2,)], compare_bridge=True
            )


def test_read_only_rank_diagnostic_exercises_all_48_pairs(blocks, tmp_path):
    from types import SimpleNamespace

    from occ_distill.candidate_b.protocol import read
    from occ_distill.candidate_b.rank_probe import diagnose
    from occ_distill.candidate_b.study import profiles

    b, t = blocks
    c = profiles(True)[1]
    c["eval_chunk"] = 4
    c["mixture"] = [{"domain": "math"}]
    c["study"]["rank_probe_per_domain"] = 1
    sample = dict(
        values=[10, 2, 3, 4, 5, 6, 7, 8, 9], n=9, a=[[5, 9]], verified=True, src="a", sha="x"
    )
    corpus = Fixtures()
    corpus.units = {"train": [dict(partition="train", domain="math", rows=[sample])]}
    with Moments(t) as stats:
        state = b.State()
        for part in engine.collate(corpus, [sample], "cpu", 4):
            engine.teacher_step(t, state, part)
    s = small(t, stats).eval().bfloat16().requires_grad_(False)
    old = {k: v.clone() for k, v in s.state_dict().items()}
    log = []
    target = SimpleNamespace(log_metrics=lambda d, step: log.append((step, d)))
    result = diagnose(tmp_path, c, {"lock": "v1"}, t, s, corpus, target)
    assert log[0][0] == 8000 and len(result) == 48 and len(log[0][1]) == 3
    assert max(abs(v["delta"]["KL_answer"]) for v in result.values()) > 0
    assert all(torch.equal(v, old[k]) for k, v in s.state_dict().items())
    meta = read(tmp_path / "runs/rank_probe.json")
    assert meta["predictions"] == 8 and meta["partition"] == "train" and meta["width"] == 32
    assert result == diagnose(tmp_path, c, {"lock": "v1"}, t, s, corpus, target)
    with pytest.raises(ValueError, match="incompatible"):
        diagnose(tmp_path, c, {"lock": "v2"}, t, s, corpus, target)


def test_both_branches_one_update_and_three_separate_histories(blocks, monkeypatch):
    b, t = blocks
    c = config()
    c["chunk_tokens"] = 4
    c["eval_chunk"] = 4
    r = dict(values=[10, 2, 3, 4, 5, 6, 7, 8, 9], n=9, a=[[6, 9]], verified=True)
    u = dict(step=1, rows=[r], partition="train")
    state = b.State()
    with Moments(t) as stats:
        for part in engine.collate(Fixtures(), [r], "cpu", 4):
            engine.teacher_step(t, state, part)
    assert len(stats) == 144 and len(state.recurrent) == 24 and len(state.kv) == 8
    s = small(t, stats)
    opt = engine.optimizer(s, c)
    calls = []
    monkeypatch.setattr(opt, "step", lambda: calls.append(1))
    result = engine.update(t, s, opt, Fixtures(), u, c, (2, 5))
    assert calls == [1]
    assert result["visits"] == 22
    assert np.isfinite(list(result.values())).all()
    assert result["full/short_self_kd"] == 0
    assert result["short/short_skipped_group_nmse"] > 0
    assert s.embedding.weight.grad is not None
    assert s.bridge["2"].diagonal.grad is not None and s.bridge["3"].diagonal.grad is None
    assert not any(p.grad is not None for p in t.parameters())
    u["partition"] = "dev"
    with pytest.raises(ValueError):
        engine.update(t, s, opt, Fixtures(), u, c, (3,))
    s.eval().requires_grad_(False).bfloat16()
    x, d = engine.measure(t, s, Fixtures(), u, c, [(), (2, 5)])
    assert x.shape == (65,)
    assert d[(2, 5)]["KL"] >= -1.0e-6
    from occ_distill.candidate_b.router_stage import stem_features

    y = stem_features(s, t.rotary_emb, r["values"][:6], 4)
    torch.testing.assert_close(x, y, atol=0.025, rtol=0.025)


def test_routed_generation_reuses_early_cache_across_left_padding(blocks, monkeypatch):
    """Compare the optimized subgroup prefill to a fresh evaluation of that same route."""
    from occ_distill.candidate_b.inference import layers
    from occ_distill.candidate_b.prefix import WithPrefix, prime, select_rows

    b, t = blocks
    rows = [[4, 3, 2, 3, 4, 3, 2, 1, 8, 9], [5, 2, 1, 4, 6, 7], [7, 8, 12, 13, 14, 17, 24, 21]]
    ids = torch.tensor([rows[0]])
    with Moments(t) as stats:
        engine.teacher_step(
            t, b.State(), dict(ids=ids, lengths=torch.tensor([len(rows[0])]), offset=0)
        )
    student = small(t, stats).eval().requires_grad_(False).bfloat16()
    for cell in student.cells:
        cell.mix.copy_(torch.tensor([0.1, -0.1]))

    class Fake(b.State):
        def __init__(self, model, n, capacity):
            super().__init__()
            self.keys = torch.arange(capacity)
            self.column = torch.zeros(1, dtype=torch.long)

        def reset(self, left):
            self.left = left

    mock = ModuleType("occ_distill.evaluation.engine")
    mock.InferenceState = Fake
    mock.inference_gdn = b.gdn_forward
    monkeypatch.setitem(sys.modules, mock.__name__, mock)
    active = (3, 4, 6)
    sequence = layers(student, active)
    cache = prime(student, t.rotary_emb, sequence[:8], rows, 0, chunk=4)
    subset = select_rows(cache, [2, 1])

    class Bound(WithPrefix):
        prefill_tokens = 4
        cache_quantum = 2048
        model = SimpleNamespace(layers=sequence, embed_tokens=student.embedding, norm=student.norm)

        def allocate(self, n, capacity):
            self.state = Fake(self.model, n, capacity)
            for k, v in cache.state.recurrent.items():
                self.state.recurrent[k] = torch.empty_like(v[:n])
            for k, v in cache.state.conv.items():
                self.state.conv[k] = torch.empty_like(v[:n])
            for k, (keys, values) in cache.state.kv.items():
                self.state.kv[k] = (torch.empty_like(keys[:n]), torch.empty_like(values[:n]))

    adapter = Bound()
    adapter.pending = subset
    result = adapter.prefill(subset.prompts, 4, 0)
    assert adapter.pending is None and adapter.state.column.item() == 8
    assert adapter.state.left.tolist() == [0, 2]
    for j, idx in enumerate((2, 1)):
        tokens = torch.tensor([rows[idx]])
        _, valid, mask, rope = b.masks_and_rope(t, tokens, torch.tensor([len(rows[idx])]), 0)
        raw = student(tokens, valid, mask, rope, b.State(), active)
        expected = torch.nn.functional.linear(raw.last[:, -1], student.embedding.weight)
        torch.testing.assert_close(result[j], expected[0], atol=0.008, rtol=0.04)
    with pytest.raises(ValueError):
        select_rows(cache, [0, 0])
