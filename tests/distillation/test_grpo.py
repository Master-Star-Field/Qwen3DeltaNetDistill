from occ_distill.training.grpo import (
    group_advantages,
    pack_rollout_group,
    clipped_policy_loss,
    completion_logprobs,
)

import torch


def test_constant_groups_and_padding_are_inert():
    advantages = group_advantages(torch.tensor([[0.0, 1.0], [1.0, 1.0]]))
    torch.testing.assert_close(advantages, torch.tensor([[-1.0, 1.0], [0.0, 0.0]]))
    current = torch.tensor([[[-1.0, float("-inf")], [-1.0, -2.0]]], requires_grad=True)
    mask = torch.tensor([[[True, False], [True, True]]])
    loss = clipped_policy_loss(current, current.detach(), current.detach(), advantages[:1], mask)
    assert torch.isfinite(loss)
    loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([[[1 / 3, 0.0], [-1 / 3, -1 / 3]]]))


def test_clipping_saturates_advantage_in_the_improving_direction():
    old = torch.full((1, 2, 1), -2.0)
    current = torch.tensor([[[-4.0], [-1.0]]], requires_grad=True)
    loss = clipped_policy_loss(
        current,
        old,
        old,
        torch.tensor([[-1.0, 1.0]]),
        torch.ones_like(old, dtype=torch.bool),
        kl_weight=0.0,
    )
    loss.backward()
    torch.testing.assert_close(current.grad, torch.zeros_like(current))


def test_pack_rollouts_masks_padding_after_eos():
    record = {
        "prompt_ids": [2, 4],
        "completion_ids": [[7, 9], [9]],
        "rollout_logprobs": [[-1.0, -0.5], [-2.0]],
        "score": [1.0, 0.0],
    }
    tokens, behavior, mask, advantage = pack_rollout_group(record, 0)
    assert tokens.tolist() == [[2, 4, 7, 9], [2, 4, 9, 0]]
    assert behavior.tolist() == [[-1.0, -0.5], [-2.0, 0.0]]
    assert mask.tolist() == [[True, True], [True, False]]
    assert advantage.tolist() == [1, -1]


def test_completion_logprobs_use_predecessors_only():
    torch.manual_seed(19)
    hidden = torch.randn(2, 5, 3, requires_grad=True)
    vocab = torch.randn(8, 3)
    tokens = torch.tensor([[2, 1, 4, 5, 6], [3, 5, 7, 0, 0]])
    mask = torch.tensor([[True, True, True], [True, False, False]])
    actual = completion_logprobs(hidden, vocab, tokens, mask, temperature=0.8, tile=2)
    dense = (hidden[:, 1:4] @ vocab.T / 0.8).log_softmax(-1)
    expected = dense.gather(-1, tokens[:, 2:, None]).squeeze(-1).masked_fill(~mask, 0)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert hidden.grad[:, 0].count_nonzero() == 0
    assert hidden.grad[:, -1].count_nonzero() == 0
    assert hidden.grad[1, 2:].count_nonzero() == 0
