"""Route once, reusing both invariant groups for the routed generation batch."""

from types import SimpleNamespace

import torch

from .routing import Prefix


def parts(state, student, rotary, blocks, width, chunk, *, tokens=None, prepared=None):
    """Left padding and per-example rotary positions agree with the static engine."""
    from occ_distill.models.blocks import block_forward

    if (tokens is None) == (prepared is None):
        raise ValueError("exactly one hidden-state source is needed")
    state.decode = False
    for left in range(0, width, chunk):
        end = min(left + chunk, width)
        state.offset = left
        pos = state.keys[left:end]
        valid = pos[None, :] >= state.left[:, None]
        seq = (pos[None, :] - state.left[:, None]).clamp_min(0)
        keys = state.keys[:end]
        mask = (
            (keys[None, None, :] <= pos[None, :, None])
            & (keys[None, None, :] >= state.left[:, None, None])
        )[:, None]
        if tokens is not None:
            hidden = student.embedding(tokens[:, left:end])
        else:
            hidden = prepared.hidden[:, prepared.trim + left : prepared.trim + end].index_select(
                0, prepared.pick
            )
        rope = rotary(hidden, seq[None].expand(3, -1, -1))
        for block in blocks:
            hidden = block_forward(block, hidden, state, valid, mask, rope)
        yield hidden


@torch.inference_mode()
def prime(student, rotary, blocks, prompts, pad, chunk=1024):
    from occ_distill.evaluation.engine import InferenceState

    if not prompts or not all(prompts) or len(blocks) != 8:
        raise ValueError("expected two full invariant groups and a nonempty batch")
    width = max(map(len, prompts))
    device = student.embedding.weight.device
    lens = list(map(len, prompts))
    state = InferenceState(SimpleNamespace(layers=blocks), len(prompts), width)
    left = torch.tensor([width - n for n in lens], device=device)
    state.reset(left)
    ids = torch.full((len(prompts), width), pad, dtype=torch.long, device=device)
    for i, prompt in enumerate(prompts):
        ids[i, -len(prompt) :] = torch.tensor(prompt, device=device)
    hidden = torch.empty(
        (len(prompts), width, student.embedding.embedding_dim),
        device=device,
        dtype=student.embedding.weight.dtype,
    )
    start = 0
    for part in parts(state, student, rotary, blocks, width, chunk, tokens=ids):
        hidden[:, start : start + part.shape[1]].copy_(part)
        start += part.shape[1]
    if start != width:
        raise RuntimeError("incomplete prefix")
    features = []
    for idx, n in enumerate(lens):
        p = Prefix(n)
        p.add(hidden[idx : idx + 1, -n:])
        features.append(p.value())
    return SimpleNamespace(
        state=state,
        hidden=hidden,
        features=features,
        student=student,
        prompts=prompts,
        rotary=rotary,
    )


def select_rows(batch, idx):
    if not idx or len(set(idx)) != len(idx) or min(idx) < 0 or max(idx) >= len(batch.prompts):
        raise ValueError("invalid subgroup")
    prompts = [batch.prompts[i] for i in idx]
    width = max(map(len, prompts))
    return SimpleNamespace(
        source=batch.state,
        hidden=batch.hidden,
        student=batch.student,
        rotary=batch.rotary,
        prompts=prompts,
        width=width,
        trim=batch.hidden.size(1) - width,
        pick=torch.tensor(idx, device=batch.hidden.device),
    )


def install(cache, prepared):
    """Copy just the selected rows, dropping redundant left padding in K and V."""
    prev = prepared.source
    cache.reset(prev.left.index_select(0, prepared.pick) - prepared.trim)
    for old, new in ((prev.recurrent, cache.recurrent), (prev.conv, cache.conv)):
        if set(old) != {0, 1, 2, 4, 5, 6}:
            raise ValueError("bad invariant GDN history")
        for k, x in old.items():
            new[k].copy_(x.index_select(0, prepared.pick))
    if set(prev.kv) != {3, 7}:
        raise ValueError("bad invariant KV history")
    for key, values in prev.kv.items():
        for old, new in zip(values, cache.kv[key], strict=True):
            rows = old[:, :, prepared.trim :].index_select(0, prepared.pick)
            new[:, :, : prepared.width].copy_(rows)


class WithPrefix:
    """Only the prefill consumes a staged prefix. Every decode step runs its own full route."""

    pending = None

    @torch.inference_mode()
    def prefill(self, prompts, max_new, pad_id, chunk=None):
        if self.pending is None:
            return super().prefill(prompts, max_new, pad_id, chunk)
        from occ_distill.models.tied_vocab import tied_scores
        from occ_distill.evaluation.kv_layout import capacity

        ctx, self.pending = self.pending, None
        if prompts != ctx.prompts:
            raise ValueError("precomputed prefix does not match these prompts")
        self.allocate(len(prompts), capacity(ctx.width, max_new, self.cache_quantum))
        install(self.state, ctx)
        for h in parts(
            self.state,
            ctx.student,
            ctx.rotary,
            self.model.layers[8:],
            ctx.width,
            chunk or self.prefill_tokens,
            prepared=ctx,
        ):
            last = h[:, -1]
        self.state.column.fill_(ctx.width)
        return tied_scores(self.model.embed_tokens, self.model.norm(last))
