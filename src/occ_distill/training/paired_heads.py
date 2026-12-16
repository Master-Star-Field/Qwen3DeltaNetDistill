"""Paired scoring with a frozen weight representation and real reconstructed heads."""

from statistics import mean

import torch

from occ_distill.training import network
from occ_distill.models.fixed_storage import logit_loss


def one(teacher, student, groups, chunks, *, backward=False, weight=0.1):
    from occ_distill.models.blocks import State

    state = State()
    offset = 0
    count = sum(c.ids.numel() for c in chunks)
    accum = torch.zeros(3, device=student.embed_tokens.weight.device)
    for c in chunks:
        width = c.ids.numel()
        with torch.set_grad_enabled(backward), torch.autocast("cuda", dtype=torch.bfloat16):
            h, valid, mask, rope = network.geometry(student, c.ids, offset)
            terms = []
            for g in range(8):
                h = network.replacement(student, groups, g, h, state, valid)
                terms.append(network.nmse(h, c.outputs[g].cuda()))
                h = network.attention(student, g, h, state, valid, mask, rope)
            final = student.norm(h)
            hidden_error = torch.stack(terms).mean() * width / count
            metrics, grad = logit_loss(
                final,
                c.final.cuda(),
                c.targets.cuda(),
                student.embed_tokens.weight,
                teacher.embed_tokens.weight,
                backward=backward,
                denominator=count - 1,
            )
            accum[:2].add_(metrics)
            accum[2].add_(hidden_error.detach())
            if backward:
                torch.autograd.backward(
                    (final, hidden_error), (grad, hidden_error.new_tensor(weight))
                )
        state.detach()
        offset += width
    if not torch.isfinite(accum).all():
        raise FloatingPointError("Nonfinite student prediction")
    return dict(zip(("kl", "ce", "hidden_nmse"), accum.tolist(), strict=True))


@torch.no_grad()
def score(teacher, student, groups, episodes):
    rows = [one(teacher, student, groups, chunks) for chunks in episodes]
    return dict(rows=rows, scores={k: mean(r[k] for r in rows) for k in rows[0]})
