"""Opt-in optimizer groups for one pass over mixed-length distillation data.

Never concatenate documents. Each callback builds fresh recurrent and attention
states, runs one complete sequence, and accumulates its gradients. Clipping is
applied once to the mean. This module does not alter the original run profile.
"""

import json
import math
import random
import hashlib
from collections import Counter
from dataclasses import dataclass

import torch

from occ_distill.training.balanced_dev import DOMAINS, domain_of


@dataclass(frozen=True)
class Update:
    domain: str
    indices: tuple[int, ...]
    tokens: int


def schedule(records, *, seed, rounds):
    """Use every source example exactly once. Give each domain one update per round.

    Inside a domain, deal blocks of descending lengths to currently lightest
    groups. The number of examples per group differs by at most one. Randomize
    ties and the order of both groups and complete examples using the same seed.
    """
    if type(seed) is not int or type(rounds) is not int or rounds <= 0:
        raise ValueError("Invalid deterministic optimizer schedule")
    buckets = {k: [] for k in DOMAINS}
    seen = set()
    sizes = []
    for i, row in enumerate(records):
        key = row["record_id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Expected distinct record identifiers")
        seen.add(key)
        sizes.append(len(row["ids"]))
        if sizes[-1] < 2:
            raise ValueError("Each document must contain a next-token pair")
        buckets[domain_of(row["recovery_domain"])].append(i)
    if any(len(part) < rounds for part in buckets.values()):
        raise ValueError("Missing complete rounds")
    rng = random.Random(seed)
    ready = {}
    for domain, indices in buckets.items():
        rng.shuffle(indices)
        indices.sort(key=sizes.__getitem__, reverse=True)
        items = [[] for _ in range(rounds)]
        totals = [0] * rounds
        order = list(range(rounds))
        for left in range(0, len(indices), rounds):
            rng.shuffle(order)
            order.sort(key=totals.__getitem__)
            portion = indices[left : left + rounds]
            for i, group in zip(portion, order[: len(portion)], strict=True):
                items[group].append(i)
                totals[group] += sizes[i]
        groups = []
        for batch, count in zip(items, totals, strict=True):
            rng.shuffle(batch)
            groups.append(Update(domain, tuple(batch), count))
        rng.shuffle(groups)
        ready[domain] = groups
    output = []
    for j in range(rounds):
        block = [ready[d][j] for d in DOMAINS]
        rng.shuffle(block)
        output.extend(block)
    return tuple(output)


def fingerprint(records, steps, *, manifest):
    """Bind the schedule, including update boundaries, to a verified corpus receipt."""
    if (
        not isinstance(manifest, str)
        or len(manifest) != 64
        or any(c not in "0123456789abcdef" for c in manifest)
        or not steps
        or len(steps) % len(DOMAINS)
    ):
        raise ValueError("Invalid manifest or round count")
    for start in range(0, len(steps), len(DOMAINS)):
        if Counter(t.domain for t in steps[start : start + len(DOMAINS)]) != Counter(DOMAINS):
            raise ValueError("Unbalanced round")
    seen = set()
    source = []
    for t in steps:
        if not t.indices:
            raise ValueError("Empty group")
        names = []
        count = 0
        for i in t.indices:
            if type(i) is not int or not 0 <= i < len(records):
                raise ValueError("Invalid record index")
            row = records[i]
            name = row["record_id"]
            if name in seen or domain_of(row["recovery_domain"]) != t.domain:
                raise ValueError("Repeated or misplaced record")
            names.append(name)
            seen.add(name)
            count += len(row["ids"])
        if t.tokens != count:
            raise ValueError("Token count mismatch")
        source.append((t.domain, names, count))
    if len(seen) != len(records):
        raise ValueError("Missing training records")
    raw = json.dumps([manifest, source], separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def gradients(update, parameters, process, *, limit):
    """Accumulate independent, episode-mean gradients in FP32 before shared clipping.

    Call after zero_grad(set_to_none=True). The caller advances the optimizer only
    on success. A failing example invalidates all gradients in the pending update.
    """
    params = list(parameters)
    if (
        not params
        or len({id(p) for p in params}) != len(params)
        or any(
            not p.requires_grad or p.dtype != torch.float32 or p.grad is not None for p in params
        )
        or not math.isfinite(limit)
        or limit <= 0
        or not update.indices
    ):
        raise ValueError("Expected distinct fresh FP32 parameters and positive clipping")
    total = {}
    size = len(update.indices)
    consumed = 0
    try:
        for i in update.indices:
            count, metrics = process(i)
            if (
                type(count) is not int
                or count < 2
                or not metrics
                or (total and metrics.keys() != total.keys())
            ):
                raise ValueError("Inconsistent sequence result")
            consumed += count
            for key, value in metrics.items():
                if not math.isfinite(value):
                    raise ValueError("Nonfinite sequence metric")
                total[key] = total.get(key, 0.0) + float(value) / size
        if consumed != update.tokens or any(p.grad is None for p in params):
            raise ValueError("Incomplete optimizer group")
        with torch.no_grad():
            for p in params:
                p.grad.div_(size)
            norm = torch.nn.utils.clip_grad_norm_(params, limit, error_if_nonfinite=True)
        return total, float(norm)
    except BaseException:
        for p in params:
            p.grad = None
        raise


def distill_gradients(update, parameters, teacher, groups, records, cfg):
    """Execute one update of the existing global loss with independent document states."""
    from occ_distill.training.network import sequence, teacher_cache

    def process(i):
        row = records[i]
        if domain_of(row["recovery_domain"]) != update.domain:
            raise ValueError("Mixed domains in an update")
        chunks = teacher_cache(teacher, [row], cfg["chunk_tokens"], global_only=True)[0]
        metrics = sequence(teacher, groups, chunks, cfg, phase="global", backward=True)
        return sum(chunk.ids.numel() for chunk in chunks), metrics

    return gradients(update, parameters, process, limit=cfg["gradient_clip"])
