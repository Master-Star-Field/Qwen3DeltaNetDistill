"""Teacher and detached full-path targets with memory-bounded vocabulary gradients."""

import torch
import torch.nn.functional as F


def ratios(x, y, active):
    """Mean per-token (or per-sequence state) NMSE. Empty masks contribute zero."""
    if x.shape != y.shape or x.shape[: active.ndim] != active.shape:
        raise ValueError("bad reconstruction geometry")
    axes = tuple(range(active.ndim, x.ndim))
    ref = y.detach().float()
    denom = ref.square().sum(axes).clamp_min(1e-6)
    error = (x.float() - ref).square().sum(axes) / denom
    return (error * active).sum() / active.sum().clamp_min(1)


def auxiliary(view, teacher, states, truth, valid, loss, scale, full=None, route=()):
    active = valid.all(1)

    def mean(v):
        return torch.stack(list(v)).mean()

    terms = {
        "group_hidden_nmse": mean(
            ratios(x, teacher.hidden[g], valid) for g, x in view.hidden.items()
        ),
        "state_nmse": mean(
            ratios(x, truth.recurrent[k], active) for k, x in states.recurrent.items()
        ),
        "ffn_output_nmse": mean(ratios(x, teacher.ffn[k], valid) for k, x in view.ffn.items()),
    }
    if route:
        terms["short_skipped_group_nmse"] = mean(
            ratios(view.hidden[g], full[g], valid) for g in route
        )
    result = scale * sum(loss[k] * v for k, v in terms.items())
    return result, {k: v.detach() * scale for k, v in terms.items()}


def project(h, weight):
    return F.linear(h, weight)


@torch.no_grad()
def logits_loss(logits, ref, batch, valid, counts, loss, peer=None, *, backward=True, tile=32):
    """Return dL/d(student logits) and additive contributions for one chunk.

    Gold disagreement suppresses local teacher/self distillation for that
    position. The normalizers are per *optimizer update*, not per chunk.
    A multiple-positive answer uses -log(sum(p_pos)/sum(p_options)).
    """
    if logits.shape != ref.shape or logits.shape[:-1] != valid.shape or tile < 1:
        raise ValueError("incompatible logits")
    n, na, ng = counts
    if not 0 < na <= n or not 0 <= ng <= na:
        raise ValueError("invalid loss normalizers")
    grad = torch.zeros_like(logits) if backward else None
    flat = logits.flatten(0, 1)
    teach = ref.flatten(0, 1)
    target = batch["labels"].flatten()
    good = valid.flatten()
    answer = batch["answers"].flatten() & good
    gold = batch["gold"].flatten() & answer
    zero = flat.new_zeros((), dtype=torch.float32)
    summary = {
        k: zero.clone()
        for k in (
            "KL",
            "CE_text",
            "CE_answer",
            "task_failure",
            "KD_text",
            "KD_answer",
            "answer_or_choice",
            "conflict",
            "short_self_kd",
        )
    }
    choice_mask = torch.zeros_like(good)
    gold_reject = torch.zeros_like(good)
    decisions = {}
    for row, pos, choice in batch["choices"]:
        j = row * valid.shape[1] + pos
        options = choice["all"]
        positive = choice["positive"]
        if not options or not positive or not set(positive) < set(options):
            raise ValueError("bad answer options")
        choice_mask[j] = True
        opt = torch.tensor(options, device=flat.device)
        pos_ids = torch.tensor(positive, device=flat.device)
        pred = opt[teach[j, opt].argmax()]
        gold_reject[j] = ~(pred == pos_ids).any()
        decisions[j] = (opt, pos_ids)
    for a in range(0, len(flat), tile):
        b = min(len(flat), a + tile)
        ix = slice(a, b)
        t = target[ix, None]
        m = good[ix]
        am = answer[ix]
        gm = gold[ix]
        p = teach[ix].float().log_softmax(-1)
        q = flat[ix].float().log_softmax(-1)
        prob = p.exp()
        kl = (prob * (p - q)).sum(-1)
        ce = -q.gather(1, t).flatten()
        conflict = (gm & p.argmax(-1).ne(target[ix])) | gold_reject[ix]
        active = m & ~conflict
        ka = am & ~conflict
        failures = q.argmax(-1).ne(target[ix])
        local_choices = {j - a: v for j, v in decisions.items() if a <= j < b}
        for j, (op, positive) in local_choices.items():
            failures[j] = ~(op[q[j, op].argmax()] == positive).any()
        summary["KL"] += (kl * m).sum() / n
        summary["CE_text"] += (ce * m).sum() / n
        summary["CE_answer"] += (ce * am).sum() / na
        summary["task_failure"] += (failures & am).sum() / na
        summary["KD_text"] += (kl * active).sum() / n
        summary["KD_answer"] += (kl * ka).sum() / na
        summary["conflict"] += conflict.sum() / max(ng, 1)
        if backward:
            student = q.exp()
            w = active * (loss["KD_text"] / n) + ka * (loss["KD_answer"] / na)
            v = (student - prob) * w[:, None]
        if peer is not None:
            s = peer.flatten(0, 1)[ix].float().log_softmax(-1)
            sp = s.exp()
            sk = (sp * (s - q)).sum(-1)
            summary["short_self_kd"] += (sk * active).sum() / n
            if backward:
                v.add_((student - sp) * active[:, None], alpha=loss["short_self_kd"] / n)
        if ng:
            summary["answer_or_choice"] += (ce * gm).sum() / ng
            if backward:
                mult = loss["answer_or_choice"] / ng
                v.add_(student * gm[:, None], alpha=mult)
                v.scatter_add_(1, t, (-mult * gm.float())[:, None])
            for j, (op, positive) in local_choices.items():
                all_scores = q[j, op]
                pos_scores = q[j, positive]
                summary["answer_or_choice"] += (
                    all_scores.logsumexp(0) - pos_scores.logsumexp(0)
                ) / ng
                if backward:
                    v[j, op] += mult * all_scores.softmax(0)
                    v[j, positive] -= mult * pos_scores.softmax(0)
        if backward:
            grad.flatten(0, 1)[ix].copy_(v)
    summary["objective"] = sum(
        loss[k] * summary[k] for k in ("KD_text", "KD_answer", "short_self_kd", "answer_or_choice")
    )
    return grad, summary
