import pytest
from occ_distill.training.policy_probe import backprop_group
from occ_distill.training.identifier_credit import identifier_credit
from occ_distill.training.verifiable_rewards import retrieval_reward

import torch


class CharacterTokenizer:
    def decode(self, tokens, skip_special_tokens=True):
        return "".join(chr(t) for t in tokens if t)


def prepare(*texts, targets=("11", "22"), ordered=False, prefix=""):
    rec = {
        "prefix": prefix,
        "temperature": 0.8,
        "responses": list(texts),
        "prompt_ids": [1, 2, 3],
        "score": [retrieval_reward(s, targets, ordered=ordered)[0] for s in texts],
        "completion_ids": [list(map(ord, s[len(prefix) :])) for s in texts],
        "rollout_logprobs": [[-0.4] * (len(s) - len(prefix)) for s in texts],
    }
    rec["credit_mask"] = identifier_credit(rec, targets, CharacterTokenizer(), ordered=ordered)
    return rec


def parts(rec):
    return [
        "".join(chr(t) for t, keep in zip(ids, row, strict=True) if keep)
        for ids, row in zip(rec["completion_ids"], rec["credit_mask"], strict=True)
    ]


def test_rewards_only_target_entries_in_better_list():
    rec = prepare("Reason with 777.\n#### 777, 11", "#### 777", "#### 11, 11, 22")
    assert parts(rec) == ["11", "777", "1122"]
    assert rec["score"] == [0.5, 0, 0.8]


def test_negative_list_does_not_penalize_correct_entry_or_syntax():
    rec = prepare("#### 11, 22", "#### 99, 11", "#### 22, 11", prefix="####")
    assert parts(rec) == ["1122", "99", "2211"]


def test_order_and_trailing_text():
    rec = prepare("#### 11, 22", "#### 22, 11", "#### 11, 22\nmistake", ordered=True)
    assert parts(rec) == ["1122", "2211", ""]


def test_abstain_without_two_trustworthy_signs():
    assert prepare("#### 11", "#### 11, 22")["credit_mask"] is None
    assert prepare("#### 11", "#### 22")["credit_mask"] is None
    assert prepare("#### 11", "bad output")["credit_mask"] is None
    rec = prepare("#### 11", "#### 99")
    rec["score"][0] = 0.33
    with pytest.raises(ValueError):
        identifier_credit(rec, ["11", "22"], CharacterTokenizer(), ordered=False)
    rec = prepare("#### 11", "#### 99")
    rec["completion_ids"][1][-1] = ord("8")
    with pytest.raises(ValueError):
        identifier_credit(rec, ["11", "22"], CharacterTokenizer(), ordered=False)


def test_logprob_mask_suppresses_reward_for_distractor():
    rec = prepare("#### 777, 11", "#### 8", "incomplete", prefix="")
    model = torch.nn.Embedding(128, 1)
    reference = torch.nn.Embedding(128, 1)
    with torch.no_grad():
        model.weight.fill_(-0.4)
        reference.weight.fill_(-0.4)
    cfg = {"context_chunk": 8, "clip": 0.2, "kl_weight": 0.01}

    def scorer(model, prompt, completion, *, temperature, chunk):
        return model(completion).squeeze(-1)

    result = backprop_group(model, reference, rec, 0, cfg, scorer=scorer)
    assert result["response_tokens"] == 3
    assert model.weight.grad[ord("1")] < 0
    assert model.weight.grad[ord("8")] > 0
    assert model.weight.grad[ord("7")] == 0
    assert torch.count_nonzero(model.weight.grad) == 2
    assert reference.weight.grad is None
    for bad in [
        [],
        [[False]] * 3,
        [[0] * len(x) for x in rec["responses"]],
        [[False] * len(x) for x in rec["responses"]],
    ]:
        with pytest.raises(ValueError):
            backprop_group(model, reference, dict(rec, credit_mask=bad), 0, cfg, scorer=scorer)
