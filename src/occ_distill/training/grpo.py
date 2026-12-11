"""Token-level GRPO objectives for verifiable OCC recovery rollouts."""

import math

import torch
import torch.nn.functional as F


def group_advantages(rewards):
    """Normalize rewards within each prompt. Constant-reward groups contribute zero."""
    rewards = rewards.float()
    centered = rewards - rewards.mean(dim=-1, keepdim=True)
    return centered / rewards.std(dim=-1, correction=0, keepdim=True).clamp_min(1e-6)


def clipped_policy_loss(
    current, rollout, reference, advantages, response_mask, *, clip=0.2, kl_weight=0.02
):
    """Compare log-probabilities of sampled tokens under three policies."""
    current = current.float().masked_fill(~response_mask, 0)
    rollout = rollout.detach().float().masked_fill(~response_mask, 0)
    reference = reference.detach().float().masked_fill(~response_mask, 0)
    log_ratio = current - rollout
    ratio = log_ratio.exp()
    advantage = advantages.detach().float().unsqueeze(-1)
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    ref_ratio = reference - current
    kl = torch.expm1(ref_ratio) - ref_ratio
    count = response_mask.sum().clamp_min(1)
    return ((kl_weight * kl - surrogate) * response_mask).sum() / count


def pack_rollout_group(record, pad_token_id, *, device=None):
    """Align completion tokens, the behavior policy, and the response-only mask."""
    completions = record["completion_ids"]
    scores = record["rollout_logprobs"]
    rewards = record["score"]
    if len(completions) < 2 or not (len(completions) == len(scores) == len(rewards)):
        raise ValueError("A rollout group needs matching completions, logprobs and rewards")
    prompt = record["prompt_ids"]
    if not prompt or any(not ids for ids in completions):
        raise ValueError("Prompt and completions must be nonempty")
    width = max(map(len, completions))
    rollout = torch.zeros((len(completions), width), device=device)
    mask = torch.zeros_like(rollout, dtype=torch.bool)
    tokens = torch.full((len(completions), len(prompt) + width), pad_token_id, device=device)
    tokens[:, : len(prompt)] = torch.as_tensor(prompt, device=device)
    for row, (ids, logprobs) in enumerate(zip(completions, scores, strict=True)):
        if len(ids) != len(logprobs):
            raise ValueError("Each sampled token must have one behavior-policy logprob")
        tokens[row, len(prompt) : len(prompt) + len(ids)] = torch.as_tensor(ids, device=device)
        rollout[row, : len(ids)] = torch.as_tensor(logprobs, device=device)
        mask[row, : len(ids)] = True
    rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)
    if not torch.isfinite(rollout).all() or not torch.isfinite(rewards).all():
        raise ValueError("Nonfinite rollout logprobs or rewards")
    return tokens, rollout, mask, group_advantages(rewards)


def completion_logprobs(hidden, embedding, tokens, response_mask, *, temperature, tile=32):
    """Project only valid completion positions to the vocabulary, in bounded tiles."""
    if not math.isfinite(temperature) or temperature <= 0 or tile < 1:
        raise ValueError("Completion scoring requires a positive temperature and tile width")
    if hidden.shape[:2] != tokens.shape or response_mask.shape[0] != tokens.shape[0]:
        raise ValueError("Hidden states, tokens and response mask do not match")
    prompt = tokens.shape[1] - response_mask.shape[1]
    if prompt < 1 or response_mask.dtype != torch.bool:
        raise ValueError("Use a nonempty prompt and boolean response mask")
    predecessors = hidden[:, prompt - 1 : -1][response_mask]
    labels = tokens[:, prompt:][response_mask]
    output = hidden.new_zeros(response_mask.shape, dtype=torch.float32)
    if not labels.numel():
        return output
    values = []
    for features, ids in zip(predecessors.split(tile), labels.split(tile), strict=True):
        logits = F.linear(features, embedding).float() / temperature
        values.append(-F.cross_entropy(logits, ids, reduction="none"))
    return output.masked_scatter(response_mask, torch.cat(values))
