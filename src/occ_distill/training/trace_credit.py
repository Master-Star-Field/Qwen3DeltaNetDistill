"""Opt-in response credit on the same verified completions as final_digits.

The margin treatment follows MCPO (arXiv:2611.14015, equations 2 and 3).
Our loss retains the original clipping rule and a separately unweighted KL.
"""

import math

import torch


def mode_for(cfg):
    mode = cfg.get("trace_credit")
    if mode is None:
        return None
    if (
        mode not in ("uniform", "margin", "contrast")
        or cfg.get("calculation_guard") != "clauses"
        or cfg.get("variant") != "loop_delta"
        or not cfg.get("verified_final_digits")
        or cfg.get("marker_arm")
        or cfg.get("branch_tokens")
        or cfg.get("formula")
    ):
        raise ValueError("Incompatible free-response credit configuration")
    return mode


def full_response(selected, mode):
    """Preserve the exact behavior sample up to the last verified digit, inclusive."""
    if mode not in ("uniform", "margin", "contrast") or set(selected["score"]) != {0.0, 1.0}:
        raise ValueError("Full response credit requires a mixed group of verified numbers")
    out = dict(selected)
    starts = out.pop("credit_start")
    for start, seq, lp in zip(starts, out["completion_ids"], out["rollout_logprobs"], strict=True):
        if type(start) is not int or not 0 <= start < len(seq) or len(seq) != len(lp):
            raise ValueError("Invalid end of free response")
    if len(set(out["indices"])) != len(starts) or len(starts) != len(out["score"]):
        raise ValueError("Unexpected comparison indices")
    out.update(trace_credit=mode, digit_starts=starts)
    return out


@torch.no_grad()
def leading_pair(scaled_logits):
    """Return two normalized probabilities, detached from the gradient graph."""
    if scaled_logits.ndim != 2 or scaled_logits.shape[-1] < 2:
        raise ValueError("Next-token probabilities require a vocabulary")
    return scaled_logits.float().softmax(-1).topk(2, dim=-1).values


@torch.no_grad()
def multipliers(pair, advantage, mode):
    if mode not in ("uniform", "margin") or pair.ndim != 2 or pair.shape[1] != 2 or not len(pair):
        raise ValueError("Invalid token-level credit input")
    if advantage.numel() != 1:
        raise ValueError("One advantage per completion is required")
    if mode == "uniform":
        return torch.ones_like(pair[:, 0], dtype=torch.float32)
    margin = pair[:, 0].float() - pair[:, 1].float()
    hesitation = ((0.9 - margin) / 0.6).clamp(0, 1)
    raw = torch.exp(advantage.float().reshape(()).sign() * math.log(4) * hesitation)
    return raw / raw.mean()


def summarize(paths):
    """Small summaries only for Comet. Full precision arrays stay in local artifacts."""
    if not paths:
        raise ValueError("No free trajectories")
    margins, weights, tail, mass, effective = [], [], 0, 0.0, 0.0
    for row in paths:
        w = row["weights"]
        pairs = row["pair"]
        start = row["start"]
        if not (len(w) == len(pairs) == len(row["current"]) == len(row["reference"])):
            raise ValueError("Unaligned trace evidence")
        if not math.isclose(sum(w) / len(w), 1.0, rel_tol=2e-6) or not 0 <= start < len(w):
            raise ValueError("Unnormalized action credit")
        for a, b in pairs:
            if not (0 <= b <= a <= 1 and a + b <= 1.00001):
                raise ValueError("Invalid leading probabilities")
            margins.append(a - b)
        weights.extend(w)
        tail += len(w) - start
        mass += sum(w[start:])
        effective += sum(w) ** 2 / sum(x * x for x in w)
    return dict(
        trace_samples=len(paths),
        trace_digit_tokens=tail,
        trace_digit_share=mass / sum(weights),
        trace_close_fraction=sum(v <= 0.3 for v in margins) / len(margins),
        trace_certain_fraction=sum(v >= 0.9 for v in margins) / len(margins),
        trace_effective_fraction=effective / len(weights),
        trace_max_weight=max(weights),
    )
