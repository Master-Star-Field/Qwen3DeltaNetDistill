"""Train-only contrast of matched arithmetic plans on free student completions.

Motivated by RLCSD (arXiv:2606.11709). Use the same frozen reference,
a single operator intervention, and bounded nonnegative GRPO reweighting.
No hinted prompt is sampled or used to evaluate a policy.
"""

import re
import json
import hashlib

import torch

from occ_distill.training.formula_credit import LETTERS, parse, operands, calculate

# The placeholder is replaced by one correct or one incorrect operator.
PLANS = {
    "balance": ("A * B + C ? D", "-", "+"),
    "pack": ("(A * B) ? C", "%", "/"),
    "rate": ("(A / B ? C / D) * E", "+", "-"),
    "reverse_amount": ("A ? B + C * D", "-", "+"),
    "fraction_left": ("A - A * B / C ? D", "-", "+"),
    "discount": ("A * B * (100 ? C) / 100 + D", "-", "+"),
    "travel": ("A * B ? C * D + E", "+", "-"),
    "target_average": ("4 * D ? A - B - C", "-", "+"),
    "ratio": ("A ? B / (B + C)", "*", "+"),
    "elapsed": ("(C - A) * 60 + D - B ? E", "-", "+"),
    "change": ("A ? B * C - D * E", "-", "+"),
    "overlap": ("A + B ? C + D", "-", "+"),
}


def plans(task):
    """Check both symbolic expressions, then render the same numbers in the same order."""
    values = operands(task)
    mask, good, bad = PLANS[task["family"]]
    result = []
    for op, correct in ((good, True), (bad, False)):
        text = mask.replace("?", op)
        expr = parse(text, len(values))
        if expr is None or (calculate(expr, values) == int(task["target"])) != correct:
            raise ValueError("Invalid training-side plan pair")
        result.append(re.sub("[A-E]", lambda m: str(values[LETTERS.index(m[0])]), text))
    return result


def prompts(task, tokenizer):
    """Return two training reference prompts differing in exactly one token."""
    from occ_distill.training.policy_probe import render

    out = []
    for text in plans(task):
        head, question, tail = task["prompt"].splitlines()
        hint = f"One possible calculation is {text}. Check this proposal independently."
        ids = render(tokenizer, {"prompt": "\n".join((head, question, hint, tail))})
        out.append(ids)
    if len(out[0]) != len(out[1]) or sum(a != b for a, b in zip(*out, strict=True)) != 1:
        raise ValueError("The plan contrast changed more than one token")
    return out


def fingerprint(contexts):
    return hashlib.sha256(json.dumps(contexts, separators=(",", ":")).encode()).hexdigest()


@torch.no_grad()
def score_pair(scorer, reference, contexts, completion, kwargs):
    if len(contexts) != 2 or len(contexts[0]) != len(contexts[1]) or "leading" in kwargs:
        raise ValueError("Expected matched frozen-reference contexts")
    ids = torch.tensor(contexts, dtype=torch.long, device=completion.device)
    if ids.ndim != 2 or int((ids[0] != ids[1]).sum()) != 1 or ids.shape[1] == 0:
        raise ValueError("Incorrect plan pair")
    scores = torch.stack(
        [scorer(reference, row, completion, **kwargs) for row in ids], dim=1
    ).float()
    if (
        scores.shape != (len(completion), 2)
        or not torch.isfinite(scores).all()
        or scores.max() > 1e-5
    ):
        raise ValueError("Invalid conditional reference evidence")
    return scores


@torch.no_grad()
def weights(pair, adv):
    """A positive advantage emphasizes actions favored under the correct plan, and conversely."""
    if pair.ndim != 2 or pair.shape[1] != 2 or not len(pair) or adv.numel() != 1:
        raise ValueError("Invalid conditional likelihoods")
    shift = (pair[:, 0].float() - pair[:, 1].float()) * adv.float().reshape(()).sign()
    raw = 1 + 3 * torch.tanh(shift.clamp_min(0))
    return raw / raw.mean()


def metrics(paths):
    evidence = [
        (a - b) * (1 if p["advantage"] > 0 else -1) for p in paths for a, b in p["contrast"]
    ]
    return dict(
        plan_concordant=sum(x > 0 for x in evidence) / len(evidence),
        plan_varying=sum(abs(x) > 0.1 for x in evidence) / len(evidence),
        plan_mean_abs=sum(abs(x) for x in evidence) / len(evidence),
    )
