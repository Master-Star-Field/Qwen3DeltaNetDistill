"""Static-cache, grouped serving on a fixed request-level route."""

from types import SimpleNamespace
from itertools import takewhile
from collections import Counter, defaultdict

import torch

from .model import route_tuple
from .prefix import WithPrefix, prime, select_rows
from .routing import select, candidates
from .router_stage import stem_features


def common_prefix(prompts):
    if not prompts or not all(prompts):
        return []
    return [col[0] for col in takewhile(lambda v: len(set(v)) == 1, zip(*prompts, strict=False))]


class Visit:
    """A view of one *executed* visit. No dense copies and no skipped recurrent state."""

    block_type = "linear_attention"

    def __init__(self, cell, d, bridge=None):
        self.cell, self.d, self.bridge = cell, d, bridge
        self.linear_attn = SimpleNamespace(**cell.geometry, layer_idx=cell.first + d)

    def apply(self, h, cache, valid, scan):
        if self.d == 0:
            cache.entry = h
        else:
            if self.bridge is not None:
                h = torch.lerp(h, cache.entry, self.cell.mix[0].to(h.dtype).tanh())
                h = self.bridge(h, cache.entry)
            h = torch.lerp(h, cache.entry, self.cell.mix[self.d - 1].to(h.dtype).tanh())
        if self.d == 2:
            cache.entry = None
        return self.cell.visit(h, self.d, cache, valid, self.bridge is not None, scan)[0]

    def __call__(self, h, *, cache, attention_mask, position_embeddings=None):
        from occ_distill.evaluation.engine import inference_gdn

        return self.apply(h, cache, attention_mask, inference_gdn)


def layers(student, route):
    route = route_tuple(route)
    blocks = []
    for g, cell in enumerate(student.cells):
        blocks.append(Visit(cell, 0))
        if g not in route:
            blocks.append(Visit(cell, 1))
        bridge = student.bridge[str(g)] if g in route else None
        blocks.append(Visit(cell, 2, bridge))
        blocks.append(student.attention[g])
    return blocks


def make_engine(student, rotary, route):
    from occ_distill.evaluation.engine import Engine

    # Use the existing static cache, fused one-token kernel and graph code.
    # Its checkpoint loader is not used for the new Step-LoRA topology.
    class Bound(WithPrefix, Engine):
        pass

    engine = Bound.__new__(Bound)
    engine.model = SimpleNamespace(
        layers=layers(student, route),
        embed_tokens=student.embedding,
        norm=student.norm,
        rotary_emb=rotary,
    )
    engine.prefill_tokens = 1024
    engine.cache_quantum = 2048
    engine.prefill_layout = "standard"
    engine.state = engine.graph = engine.shape = None
    return engine


class Requests:
    def __init__(self, student, rotary, router, policy):
        self.student = student
        self.rotary = rotary
        self.router = router
        self.policy = policy
        self.active = None
        self.fixed = None
        self.count = Counter()

    def decide(self, prompt):
        m = ()
        if prompt and self.router is not None and self.policy["max_skips"] > 0:
            x = stem_features(self.student, self.rotary, prompt, 1024)
            m = select(candidates(self.router, x), self.policy)
        self.count[m] += 1
        return m

    def usage(self):
        n = sum(self.count.values())
        return dict(
            requests=n,
            mean_visits=(sum((24 - len(m)) * v for m, v in self.count.items()) / n if n else None),
            histogram={"-".join(map(str, m)) or "full": v for m, v in self.count.items()},
        )

    def bind(self, m):
        m = route_tuple(m)
        if self.active != m:
            self.release_batch()
            self.fixed = make_engine(self.student, self.rotary, m)
            self.active = m
        return self.fixed

    def release_batch(self):
        if self.fixed is not None:
            self.fixed.release_batch()
        self.active = self.fixed = None

    def groups(self, prompts, pad):
        siblings = defaultdict(list)
        cached = None
        if self.router is not None and self.policy["max_skips"] > 0:
            cached = prime(self.student, self.rotary, layers(self.student, ())[:8], prompts, pad)
            for i, x in enumerate(cached.features):
                mask = select(candidates(self.router, x), self.policy)
                self.count[mask] += 1
                siblings[mask].append(i)
        else:
            for i, p in enumerate(prompts):
                siblings[self.decide(p)].append(i)
        # The currently resident graph can be reused only for its own mask.
        for m in sorted(siblings, key=lambda m: m != self.active):
            engine = self.bind(m)
            if cached is not None:
                engine.pending = select_rows(cached, siblings[m])
            yield engine, siblings[m]

    @torch.inference_mode()
    def generate(self, prompts, max_new, pad_id, eos_ids):
        results = [None] * len(prompts)
        for engine, idx in self.groups(prompts, pad_id):
            output = engine.generate([prompts[i] for i in idx], max_new, pad_id, eos_ids)
            for i, v in zip(idx, output, strict=True):
                results[i] = v
        return results

    @torch.inference_mode()
    def prefill(self, prompts, max_new, pad_id):
        results = [None] * len(prompts)
        for engine, idx in self.groups(prompts, pad_id):
            output = engine.prefill([prompts[i] for i in idx], max_new, pad_id)
            for i, v in zip(idx, output, strict=True):
                results[i] = v.clone()
        return torch.stack(results)


@torch.inference_mode()
def score_batch(engine, records, pad_id):
    """Sum log likelihood over continuation tokens only, with the archived shift."""
    width = max(len(row[0]) - 1 for row in records)
    engine.allocate(len(records), ((width + 2047) // 2048) * 2048)
    left = torch.tensor([width + 1 - len(x) for x, _ in records], device="cuda")
    engine.state.reset(left)
    ids = torch.full((len(records), width + 1), pad_id, device="cuda", dtype=torch.long)
    first = []
    for j, (tokens, n) in enumerate(records):
        if not 0 < n < len(tokens):
            raise ValueError("empty context or continuation")
        p = width + 1 - len(tokens)
        ids[j, p:] = torch.tensor(tokens, device="cuda")
        first.append(p + n - 1)
    scores = torch.zeros(len(records), device="cuda")
    for left in range(0, width, engine.prefill_tokens):
        u = min(width, left + engine.prefill_tokens)
        h = engine.forward(ids[:, left:u], left, all_hidden=True)
        valid = (
            torch.arange(left, u, device="cuda")[None, :]
            >= torch.tensor(first, device="cuda")[:, None]
        )
        for ix in valid.nonzero().split(64):
            if not len(ix):
                continue
            b, t = ix.unbind(1)
            logits = torch.nn.functional.linear(h[b, t], engine.model.embed_tokens.weight).float()
            y = ids[b, left + t + 1]
            lp = logits.gather(1, y[:, None])[:, 0] - logits.logsumexp(-1)
            scores.index_add_(0, b, lp)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("nonfinite option scores")
    return scores.tolist()


def choice_scores(engine, docs, tk):
    """All continuations for one question are scored with one common route."""

    def encode(text):
        return tk(text, add_special_tokens=False).input_ids

    buckets = defaultdict(list)
    out = []
    for i, doc in enumerate(docs):
        ctx = []
        seq = []
        for context, answer in doc["arguments"]:
            original = context + answer
            bare = context.rstrip()
            if not bare:
                raise ValueError("missing prompt")
            ctx.append(encode(bare))
            seq.append((encode(original), len(ctx[-1])))
        # For Winogrande the substituted option is part of the nominal context.
        # Never expose option-specific suffixes to the policy.
        route = engine.decide(common_prefix(ctx))
        out.append([None] * len(ctx))
        for j, (tokens, n) in enumerate(seq):
            buckets[route].append((len(tokens), i, j, tokens, n))
    for mask, rows in buckets.items():
        fixed = engine.bind(mask)
        rows.sort(key=lambda x: x[:3])
        for p in range(0, len(rows), 16):
            batch = rows[p : p + 16]
            values = score_batch(fixed, [(r[3], r[4]) for r in batch], tk.pad_token_id)
            for (_, i, j, _, _), lp in zip(batch, values, strict=True):
                out[i][j] = lp
    return out
