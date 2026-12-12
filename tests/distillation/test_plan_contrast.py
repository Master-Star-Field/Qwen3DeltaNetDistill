import json
from copy import deepcopy
from pathlib import Path

import pytest
from occ_distill.data.holdout_guard import digest
from occ_distill.training.policy_probe import backprop_group
from occ_distill.training.trace_credit import mode_for, leading_pair, full_response
from occ_distill.training.trace_verify import check_trace
from occ_distill.training.plan_contrast import plans, prompts, weights, score_pair, fingerprint

import torch


def task():
    prompt = (
        "The evening journal.\n"
        "I have 3 crates of 9 toys and 7 loose toys. How many remain after 4 are taken?\n"
        "Use at most two short calculations. End with #### and the number."
    )
    return dict(
        prompt=prompt, id=digest(prompt), kind="math", family="balance", split="policy", target="30"
    )


def test_match_preserves_policy():
    def profile(m):
        return json.loads(Path(f"configs/distillation/loop_{m}.json").read_text())

    c = profile("contrast")
    assert mode_for(c) == "contrast"
    assert c == dict(profile("uniform"), trace_credit="contrast")
    assert plans(task()) == ["3 * 9 + 7 - 4", "3 * 9 + 7 + 4"]

    class Tokenizer:
        def apply_chat_template(self, turns, **kwargs):
            assert not kwargs["enable_thinking"]
            assert len(turns) == 1 and turns[0]["role"] == "user"
            return list(turns[0]["content"].encode())

    before = task()
    a, b = prompts(before, Tokenizer())
    assert len(a) == len(b) and sum(x != y for x, y in zip(a, b, strict=True)) == 1
    assert b"30" not in bytes(a)
    assert before == task()
    assert fingerprint([a, b]) != fingerprint([b, a])


@pytest.mark.parametrize(
    "edit",
    [
        {"target": "21"},
        {"split": "policy_dev"},
        {"kind": "count_tags"},
        {"family": "exchange"},
        {"id": "wrong"},
    ],
)
def test_unverified_tasks(edit):
    with pytest.raises(ValueError):
        plans(dict(task(), **edit))


def test_directions_and_equal_logp():
    x = torch.tensor([[-2.0, -3.0], [-3.0, -2.0], [-0.2, -0.2]], requires_grad=True)
    for sign in (-1, 1):
        w = weights(x, torch.tensor(sign))
        assert torch.isclose(w.mean(), torch.tensor(1.0))
        assert (w[0] - w[1]) * sign > 0
        assert not w.requires_grad
        assert w.min() >= 0.25 and w.max() <= 4
        torch.testing.assert_close(w, weights(x.flip(1), torch.tensor(-sign)))
    assert torch.equal(weights(torch.zeros_like(x), torch.tensor(1.0)), torch.ones(3))
    with pytest.raises(ValueError):
        score_pair(None, None, [[1, 2], [1, 2]], torch.tensor([5, 4]), {})


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_adapted_contrast_loss(device):
    cfg = json.loads(Path("configs/distillation/loop_contrast.json").read_text())
    torch.manual_seed(1276)
    policy = torch.nn.Embedding(11, 11, device=device)
    ref = deepcopy(policy).requires_grad_(False)
    seen = []

    def score(net, prompt, completion, temperature, chunk, leading=None):
        if net is policy:
            assert prompt.tolist() == [6, 1]
        else:
            assert not torch.is_grad_enabled()
            seen.append(prompt.tolist())
        ids = torch.cat((prompt[-1:], completion[:-1]))
        logits = net(ids).float() / temperature
        if leading is not None:
            leading.append(leading_pair(logits))
        return logits.log_softmax(-1).gather(1, completion[:, None])[:, 0]

    group = dict(
        id="task",
        prompt_ids=[6, 1],
        completion_ids=[[2, 3, 4, 5], [6, 2, 7]],
        temperature=0.8,
        indices=[0, 5],
        score=[1.0, 0.0],
        credit_start=[2, 2],
    )
    with torch.no_grad():
        group["rollout_logprobs"] = [
            score(
                policy,
                torch.tensor([6, 1], device=device),
                torch.tensor(c, device=device),
                0.8,
                512,
            ).tolist()
            for c in group["completion_ids"]
        ]
    record = full_response(group, "contrast")
    pair = [[6, 7, 8], [6, 7, 9]]
    with pytest.raises(ValueError):
        backprop_group(policy, ref, record, 0, cfg, scorer=score, paths=[])
    record["plan_contexts"] = pair
    rows = []
    event = backprop_group(policy, ref, record, 0, cfg, scorer=score, paths=rows)
    assert seen == [[6, 1], *pair] * 2
    assert ref.weight.grad is None
    assert policy.weight.grad[8:].abs().sum() == 0
    assert policy.weight.grad.abs().sum() > 0
    evidence = dict(id="task", step=7, mode="contrast", paths=rows, plan_sha256=fingerprint(pair))
    assert check_trace(dict(event, step=7), evidence, group, cfg)["tokens"] == 7
    g = policy.weight.grad.clone()
    policy.zero_grad()
    loss = 0.0
    for sign, path, sample in zip([1, -1], rows, group["completion_ids"], strict=True):
        actions = torch.tensor(sample, device=device)
        live = score(policy, torch.tensor([6, 1], device=device), actions, 0.8, 512)
        with torch.no_grad():
            a, b = [score(ref, torch.tensor(h, device=device), actions, 0.8, 512) for h in pair]
            raw = 1 + 3 * torch.tanh(torch.relu((a - b) * sign))
            expected = raw / raw.mean()
        torch.testing.assert_close(torch.tensor(path["weights"], device=device), expected)
        loss = loss - (expected * sign * torch.exp(live - live.detach())).sum() / 7
    loss.backward()
    torch.testing.assert_close(g, policy.weight.grad)
    for field in ("weights", "contrast", "current"):
        bad = deepcopy(evidence)
        bad["paths"][0][field].pop()
        with pytest.raises(ValueError):
            check_trace(dict(event, step=7), bad, group, cfg)
    wrong = deepcopy(evidence)
    wrong["paths"][0]["contrast"][0] = [-0.02, -7.8]
    with pytest.raises(ValueError):
        check_trace(dict(event, step=7), wrong, group, cfg)
