import copy
import json
from pathlib import Path

import pytest
from occ_distill.training.policy_probe import backprop_group
from occ_distill.training.trace_credit import mode_for, multipliers, leading_pair, full_response
from occ_distill.training.trace_verify import check_trace

import torch

ROOT = Path(__file__).resolve().parents[2]


def profile(mode="margin"):
    return json.loads((ROOT / "configs/distillation" / f"loop_{mode}.json").read_text())


def test_settings_are_single_factor():
    baseline = profile("grpo")
    assert mode_for(baseline) is None
    for mode in ("uniform", "margin"):
        assert profile(mode) == dict(baseline, trace_credit=mode, calculation_guard="clauses")
        assert mode_for(profile(mode)) == mode
    for edit in [
        {"marker_arm": True},
        {"calculation_guard": "lines"},
        {"trace_credit": "unsafe"},
        {"variant": "wrr"},
        {"branch_tokens": 12},
        {"formula": {"tokens": 128}},
        {"verified_final_digits": False},
    ]:
        with pytest.raises(ValueError):
            mode_for(dict(profile(), **edit))


def test_pair_is_detached_and_normalized():
    logits = torch.tensor(
        [[0.0, 0.0, -100.0], [1.0, 2.0, 3.0], [100.0, 0.0, -100.0]], requires_grad=True
    )
    pair = leading_pair(logits)
    assert not pair.requires_grad
    torch.testing.assert_close(pair, logits.softmax(dim=1).sort(descending=True).values[:, :2])
    with pytest.raises(ValueError):
        leading_pair(logits[:, :1])


def test_completion_wise_scaling_and_signed_rule():
    inp = torch.tensor([[0.95, 0.05], [0.8, 0.2], [0.4, 0.4], [0.65, 0.35]], requires_grad=True)
    for sign, base in [(1, [1, 2, 4, 4]), (-1, [1, 0.5, 0.25, 0.25]), (0, [1] * 4)]:
        a = torch.tensor(float(sign), requires_grad=True)
        w = multipliers(inp, a, "margin")
        expected = torch.tensor(base, dtype=torch.float)
        torch.testing.assert_close(w, expected / expected.mean())
        assert not w.requires_grad
        torch.testing.assert_close(multipliers(inp, a, "uniform"), torch.ones(4))


def setup(device):
    cfg = profile()
    torch.manual_seed(93)
    model = torch.nn.Embedding(13, 13, device=device)
    ref = copy.deepcopy(model).requires_grad_(False)
    with torch.no_grad():
        model.weight[3, 1] += 0.14

    def score(net, prompt, completion, temperature, chunk, leading=None):
        inputs = torch.cat((prompt[-1:], completion[:-1]))
        probs = net(inputs) / temperature
        if leading is not None:
            leading.extend(leading_pair(t) for t in probs.split(2))
        return probs.log_softmax(dim=-1).gather(1, completion[:, None]).squeeze(1)

    group = dict(
        id="task",
        prompt_ids=[0, 1, 2],
        temperature=0.8,
        completion_ids=[[3, 1, 6, 9], [7, 10], [4, 2, 6, 8, 2]],
        score=[1.0, 0.0, 1.0],
        indices=[0, 3, 7],
        credit_start=[2, 1, 4],
    )
    with torch.no_grad():
        group["rollout_logprobs"] = [
            score(
                model,
                torch.tensor(group["prompt_ids"], device=device),
                torch.tensor(c, device=device),
                0.8,
                512,
            ).tolist()
            for c in group["completion_ids"]
        ]
    return cfg, model, ref, score, group


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("mode", ["uniform", "margin"])
def test_objective_gradient_and_replay(device, mode):
    cfg, model, ref, score, group = setup(device)
    cfg["trace_credit"] = mode
    # Deliberately include clipped positive and negative samples.
    group["rollout_logprobs"][0][2] -= 0.4
    group["rollout_logprobs"][1][0] += 0.4
    paths = []
    selected = full_response(group, mode)
    assert "credit_start" in group and "credit_start" not in selected
    result = backprop_group(model, ref, selected, 12, cfg, scorer=score, paths=paths)
    event = dict(step=11, **result)
    out = check_trace(event, dict(id="task", step=11, mode=mode, paths=paths), group, cfg)
    assert (
        out["tokens"] == 11
        and out["digits"] == 4
        and result["clip_fraction"] == pytest.approx(2 / 11)
    )
    assert ref.weight.grad is None
    g = model.weight.grad.clone()
    assert g[0].abs().sum() == 0 and g[3].abs().sum() > 0
    assert g[12].abs().sum() == 0
    model.zero_grad()
    loss = 0.0
    for i, ids in enumerate(group["completion_ids"]):
        y = torch.tensor(ids, device=device)
        logits = model(torch.tensor([2] + ids[:-1], device=device)) / 0.8
        logp = logits.log_softmax(-1)[torch.arange(len(y), device=device), y]
        p = logits.detach().softmax(-1).sort(descending=True).values
        h = ((0.9 - p[:, 0] + p[:, 1]) / 0.6).clamp(0, 1)
        w = (4 ** (h if i != 1 else -h)) if mode == "margin" else torch.ones_like(h)
        adv = (2**-0.5 if i != 1 else -(2**0.5)) * w / w.mean()
        baseline = score(ref, torch.tensor([2], device=device), y, 0.8, 512)
        r = (logp - torch.tensor(group["rollout_logprobs"][i], device=device)).exp()
        z = baseline - logp
        loss = (
            loss
            + (0.04 * (z.exp() - 1.0 - z) - torch.minimum(adv * r, adv * r.clamp(0.8, 1.2))).sum()
            / 11
        )
    loss.backward()
    torch.testing.assert_close(model.weight.grad, g, rtol=3e-5, atol=2e-7)
    if mode == "uniform":
        model.zero_grad()
        basic = {**group, "credit_start": [0, 0, 0]}
        original = backprop_group(model, ref, basic, 12, cfg, scorer=score)
        torch.testing.assert_close(model.weight.grad, g)
        assert original["loss"] == pytest.approx(result["loss"], abs=1e-6)


def test_trace_integrity():
    cfg, model, ref, score, group = setup("cpu")
    paths = []
    selected = full_response(group, "margin")
    result = backprop_group(model, ref, selected, 12, cfg, scorer=score, paths=paths)
    event = dict(step=1, **result)
    args = dict(id="task", step=1, mode="margin", paths=paths)
    for field in ("weights", "current", "reference", "pair"):
        wrong = copy.deepcopy(args)
        wrong["paths"][0][field][0] = [1.0, 1.0] if field == "pair" else 0.45
        with pytest.raises(ValueError):
            check_trace(event, wrong, group, cfg)
    for field in (
        "loss",
        "trace_digit_share",
        "trace_effective_fraction",
        "trace_max_weight",
        "trace_samples",
    ):
        with pytest.raises(ValueError):
            check_trace({**event, field: 5.0}, args, group, cfg)
    with pytest.raises(ValueError):
        backprop_group(model, ref, selected, 12, cfg, scorer=score)
    with pytest.raises(ValueError):
        full_response(dict(group, score=[1.0, 1.0, 1.0]), "uniform")
    with pytest.raises(ValueError):
        full_response(dict(group, credit_start=[-1, 1, 1]), "margin")
