"""Supervised distillation with a teacher's change in odds under an altered query."""

import torch
from torch.nn import functional as F


def margins(logits, options):
    """Fixed order. The first target is correct on the first two views only."""
    if logits.ndim != 3 or logits.shape[1] != 4 or options.shape != (len(logits), 2):
        raise ValueError("Four matched views and two candidates are required")
    pair = logits.gather(-1, options[:, None].expand(-1, 4, -1)).float()
    return pair[:, :, 0] - pair[:, :, 1]


def signal(gaps):
    """Separate evidence for the changed query from variation under paraphrase."""
    if gaps.ndim != 2 or gaps.shape[1] != 4:
        raise ValueError("Unmatched semantic quadruplet")
    a, b, c, d = gaps.float().unbind(1)
    change = (a + b - c - d) / 4
    form = ((a - b).abs() + (c - d).abs()) / 4
    return change, form


def selective_penalty(student, teacher):
    """No teaching signal from an unreliable contrast or from a common bias."""
    if student.shape != teacher.shape:
        raise ValueError("Incompatible margin shapes")
    goal, noise = signal(teacher.detach())
    delta, _ = signal(student)
    gate = ((goal - noise) / 3).clamp(min=0, max=1)
    # Saturate only the target. Avoid suppressing an already larger, correct change.
    residual = (goal.clamp(0, 8) - delta).clamp_min(0) / 4
    error = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none", beta=0.25)
    return (gate * error).mean(), gate


def objective(student, teacher, options, *, scale):
    if student.shape != teacher.shape or student.ndim != 3 or student.shape[1] != 4:
        raise ValueError("Mismatched distributions")
    if len(options) == 0 or bool((options[:, 0] == options[:, 1]).any()):
        raise ValueError("Indistinguishable labels")
    if scale not in (0.0, 0.5):
        raise ValueError("Undeclared objective")
    s = student.float()
    t = teacher.detach().float()
    targets = options.repeat_interleave(2, dim=1).flatten()
    s_log = F.log_softmax(s.flatten(0, 1), dim=-1)
    t_log = F.log_softmax(t.flatten(0, 1), dim=-1)
    ce = F.nll_loss(s_log, targets)
    kl = F.kl_div(s_log, t_log, log_target=True, reduction="batchmean")
    delta, gate = selective_penalty(margins(s, options), margins(t, options))
    base = 0.5 * (ce + kl)
    total = base + scale * delta
    return total, dict(
        ce=ce.detach(),
        kl=kl.detach(),
        penalty=delta.detach(),
        gate=gate.mean(),
        active=(gate > 0).float().mean(),
        loss=total.detach(),
    )


def readout(logits, options):
    """Return scores for free first-token choice as well as forced pair preference."""
    s = logits.float()
    z = margins(s, options)
    delta, form = signal(z)
    expected = options.repeat_interleave(2, dim=1)
    hits = s.argmax(-1) == expected
    signs = z.new_tensor([1, 1, -1, -1])
    right = z * signs > 0
    chosen = s.gather(-1, options[:, None].expand(-1, 4, -1))
    mass = (chosen.logsumexp(-1) - s.logsumexp(-1)).exp().clamp_max(1)
    nll = s.logsumexp(-1) - s.gather(-1, expected[..., None]).squeeze(-1)
    return dict(
        accuracy=hits.float().mean(1),
        whole=hits.all(1).float(),
        ranking=right.float().mean(1),
        both=right.all(1).float(),
        evidence=delta,
        form=form,
        probability=mass.mean(1),
        nll=nll.mean(1),
        bias=z.mean(1).abs(),
        same=(s.argmax(-1)[:, 0] == s.argmax(-1)[:, 2]).float(),
    )
