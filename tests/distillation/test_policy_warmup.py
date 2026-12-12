import json
from types import SimpleNamespace
from pathlib import Path

import pytest
from occ_distill.runtime.io import sha256
from occ_distill.data.warm_pairs import NO_THINK, supervised
from occ_distill.data.loop_curriculum import example, encode_chat
from occ_distill.training.policy_warmup import (
    pack,
    score,
    derive,
    metrics,
    objective,
    learning_rate,
)

import torch


class Alphabet:
    def encode(self, text, **kw):
        return SimpleNamespace(
            ids=[ord(x) for x in text], offsets=[(i, i + 1) for i in range(len(text))]
        )

    def decode(self, ids, **kw):
        return "".join(chr(i) for i in ids)


@pytest.mark.parametrize("kind", ["math", "ordering"])
def test_warm_examples_keep_the_causal_prefix(kind):
    tok = Alphabet()
    for i in range(12):
        task = example("train", kind, i, 13)
        row = encode_chat(tok, task)
        result = supervised(row, tok, "train", 1024)
        roles = result["roles"]
        begin = next(i for i, role in enumerate(roles) if role)
        assert tok.decode(result["ids"][:begin]).endswith(NO_THINK)
        assert tok.decode(result["ids"][begin:]) == task["solution"] + "<|im_end|>"
        assert (
            tok.decode([i for i, r in zip(result["ids"], roles, strict=True) if r == 3])
            == task["target"]
        )
        assert (2 in roles) == (kind == "math")
        for split in ("policy", "policy_dev"):
            with pytest.raises(ValueError):
                supervised(row, tok, split, 1024)
        bad = encode_chat(tok, {**task, "solution": task["solution"] + "8"})
        with pytest.raises(ValueError, match="solution"):
            supervised(bad, tok, "train", 1024)
        row["assistant"][0] = 1
        with pytest.raises(ValueError, match="assistant"):
            supervised(row, tok, "train", 1024)


def test_no_math_family_transfer_from_dev():
    t = Alphabet()
    for split, i in (("validation", 12), ("policy_dev", 14)):
        row = encode_chat(t, example(split, "math", i, 912))
        with pytest.raises(ValueError, match="family"):
            supervised(row, t, "train", 1024)
        for kind in ("math", "ordering"):
            wrong = encode_chat(t, example(split, kind, 0, 912))
            with pytest.raises(ValueError, match="split header"):
                supervised(wrong, t, "train", 1024)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
        ),
    ],
)
def test_masked_full_context_and_gradient_against_direct_ce(device):
    rows = [
        dict(ids=[2, 18, 3, 7, 9, 10], roles=[0, 0, 2, 1, 3, 1], split="train"),
        dict(ids=[5, 11, 16, 10], roles=[0, 0, 3, 1], split="train"),
    ]
    ids, roles, lengths = pack(rows, 8, 0, "train", device)
    assert lengths.tolist() == [6, 4]
    torch.manual_seed(73)
    x = torch.randn(2, 8, 12, device=device, requires_grad=True)
    weight = torch.randn(20, 12, device=device)
    h = x.cumsum(1)
    losses, correct, tags = score(h, weight, ids, roles, 2)
    assert tags.tolist() == [2, 1, 3, 1, 3, 1]
    direct = torch.nn.functional.cross_entropy(
        (h[:, :-1] @ weight.T).transpose(-1, -2), ids[:, 1:], reduction="none"
    )
    weights = (roles[:, 1:] > 0).float() + (roles[:, 1:] == 2).float()
    ref = (direct * weights).sum() / weights.sum()
    obj = objective(losses, tags, 1.0)
    torch.testing.assert_close(ref, obj)
    (actual,) = torch.autograd.grad(obj, x, retain_graph=True)
    (target,) = torch.autograd.grad(ref, x)
    torch.testing.assert_close(actual, target)
    assert (actual[:, :2].abs().sum(dim=-1) > 0).all()
    assert not actual[0, 5:].count_nonzero() and not actual[1, 3:].count_nonzero()
    stats = metrics(losses, correct, tags)
    assert (
        stats["trace_digit_tokens"] == 1
        and stats["response_tokens"] == 6
        and stats["final_tokens"] == 2
    )
    with pytest.raises(ValueError):
        pack(rows, 6, 0, "validation", device)
    with pytest.raises(ValueError):
        pack(rows, 4, 0, "train", device)


def test_warm_study_holds_rl_fixed(tmp_path):
    folder = Path(__file__).resolve().parents[2] / "configs/distillation"
    profile = json.loads((folder / "wrr_warm.json").read_text())
    base = json.loads((folder / "wrr_branch.json").read_text())
    assert {k: v for k, v in profile.items() if k != "warm_start"} == base
    cfg = profile["warm_start"]
    assert cfg["batch"] * cfg["steps"] == 12 * cfg["each_math"] + cfg["ordering"]
    assert learning_rate(cfg, cfg["warmup_steps"]) == cfg["lr"]
    assert learning_rate(cfg, cfg["steps"]) == pytest.approx(0.2 * cfg["lr"])
    with pytest.raises(ValueError):
        learning_rate(cfg, 0)
    (tmp_path / "training.pt").write_bytes(b"supervised weights")
    (tmp_path / "READY").write_text("complete")
    (tmp_path / "channel-selection.json").write_text(
        json.dumps({"active_groups": base["active_groups"], "variant": "wrr"})
    )
    info = dict(
        step=cfg["steps"],
        updates=cfg["steps"],
        parent_sha256=profile["checkpoint_sha256"],
        training_sha256=sha256(tmp_path / "training.pt"),
        changed_bfloat16={"p": 4},
    )
    (tmp_path / "manifest.json").write_text(json.dumps(info))
    result = derive(profile, info, tmp_path)
    assert {k for k in result if result[k] != base[k]} == {
        "selection_sha256",
        "parent_step",
        "checkpoint_sha256",
    }
    for changes in (dict(parent_sha256="wrong"), dict(updates=10), dict(changed_bfloat16={"p": 0})):
        with pytest.raises(ValueError):
            derive(profile, {**info, **changes}, tmp_path)
    (tmp_path / "training.pt").write_bytes(b"tamper")
    with pytest.raises(ValueError):
        derive(profile, info, tmp_path)
