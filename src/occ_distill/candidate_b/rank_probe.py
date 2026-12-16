"""Post-export train-only finite ablations. Never re-allocate rank in this job."""

from contextlib import nullcontext, contextmanager
from statistics import fmean
from collections import Counter, defaultdict

import torch

from .data import collate, denominators
from .model import WIDTH, StepProjection
from .train import progress
from .engine import add, amp, as_numbers, teacher_step
from .protocol import read, fingerprint
from .artifacts import atomic
from .objective import project, logits_loss

KEYS = ("KL", "KL_answer", "CE_answer")


def anchors(corpus, c):
    """Deterministic, complete sequences. Prefer different sources within a domain."""
    n = c["study"]["rank_probe_per_domain"]
    by_domain = defaultdict(list)
    for unit in corpus.units["train"]:
        if unit["partition"] != "train":
            raise ValueError("rank probe must not see reserved samples")
        domain = unit["domain"]
        cap = 8192 if domain == "long" else 1024
        by_domain[domain].extend(r for r in unit["rows"] if 1 < r["n"] <= cap + 1)
    if set(by_domain) != {x["domain"] for x in c["mixture"]}:
        raise ValueError("missing domains")
    result = []
    for domain, pool in sorted(by_domain.items()):
        rows = sorted(pool, key=lambda r: r["sha"])
        if len(rows) < n:
            raise ValueError("incomplete rank probe")
        picked = set()
        for _ in range(n):
            i = next((j for j, r in enumerate(rows) if r["src"] not in picked), 0)
            r = rows.pop(i)
            picked.add(r["src"])
            result.append((domain, r))
    if len({r["sha"] for _, r in result}) != len(result):
        raise ValueError("repeated probe sample")
    return result


def tile_bytes(projection):
    """Two BF16 factor pairs, two gates with bias and (if present) skipped-visit bias."""
    m, n = projection.weight.shape
    return 2 * (2 * (WIDTH * (m + n) + n + 1) + int(projection.skip_bias is not None))


@contextmanager
def ablate(projection, chunks):
    """Mask the last gated tile at both corrected visits, then remove the hook."""
    if projection.training or torch.is_grad_enabled() or chunks < 1:
        raise ValueError("only probe frozen models")
    counts = Counter()

    def mute(mod, args, kwargs):
        depth = kwargs["depth"]
        if depth:
            counts[depth] += 1
            return args, {**kwargs, "mute_last": True}

    handle = projection.register_forward_pre_hook(mute, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()
    if counts != {1: chunks, 2: chunks}:
        raise RuntimeError("incomplete rank intervention")


@torch.inference_mode()
def probe_record(teacher, student, corpus, row, c, variants):
    """Cache one teacher sequence, always reset student state between interventions."""
    from occ_distill.models.blocks import State

    device = student.embedding.weight.device
    counts = denominators({"rows": [row]})
    cached = []
    truth = State()
    with amp(device):
        for b in collate(corpus, [row], device, c["eval_chunk"]):
            ref, valid, mask, rope = teacher_step(teacher, truth, b)
            cached.append((b, valid, mask, rope, project(ref.last, teacher.embed_tokens.weight)))
        del truth, ref
        values = {}
        for name, mod in [("full", None), *variants.items()]:
            state = State()
            totals = defaultdict(float)
            with ablate(mod, len(cached)) if mod is not None else nullcontext():
                for b, valid, mask, rope, ref_logits in cached:
                    out = student(b["ids"], valid, mask, rope, state, ())
                    logits = project(out.last, student.embedding.weight)
                    _, metrics = logits_loss(
                        logits, ref_logits, b, valid, counts, c["loss"], backward=False, tile=64
                    )
                    add(totals, {k: metrics[k] for k in KEYS})
                    del out, logits
            values[name] = as_numbers(totals)
            del state
    return values


@torch.inference_mode()
def diagnose(root, c, locked, teacher, student, corpus, exp):
    """Called only after exports and the router policy are locked."""
    if student.training or teacher.training or any(p.requires_grad for p in student.parameters()):
        raise ValueError("rank probe requires a frozen student and teacher")
    variants = {
        f"{g}.{key}": m
        for g, cell in enumerate(student.cells)
        for key, m in cell.projections.items()
    }
    if len(variants) != 48 or any(not isinstance(m, StepProjection) for m in variants.values()):
        raise ValueError("wrong rank probe layout")
    rows = anchors(corpus, c)
    if not rows:
        raise ValueError("no calibration rows")
    identity = fingerprint(locked)
    observed = []
    for i, (dom, row) in enumerate(rows, 1):
        path = root / "runs/rank_probe" / f"{i:04d}.json"
        if not path.exists():
            values = probe_record(teacher, student, corpus, row, c, variants)
            item = dict(
                id=row["sha"],
                domain=dom,
                source=row["src"],
                partition="train",
                n=row["n"] - 1,
                binding=identity,
                scores=values,
            )
            atomic(path, dict(payload=item, sha=fingerprint(item)))
        data = read(path)
        item = data["payload"]
        if (
            fingerprint(item) != data["sha"]
            or item["binding"] != identity
            or item["id"] != row["sha"]
            or item["partition"] != "train"
            or item["domain"] != dom
            or set(item["scores"]) != set(variants) | {"full"}
        ):
            raise ValueError("incompatible rank probe observation")
        observed.append(item)
        progress(root, "rank_probe", i, len(rows))
    summary = {}
    for name, mod in variants.items():
        delta = {
            key: fmean(item["scores"][name][key] - item["scores"]["full"][key] for item in observed)
            for key in KEYS
        }
        size = tile_bytes(mod)
        summary[name] = dict(
            delta=delta,
            bytes_if_removed=size,
            delta_answer_kl_per_MB=delta["KL_answer"] * 1e6 / size,
        )
    atomic(
        root / "runs/rank_probe.json",
        dict(
            binding=identity,
            partition="train",
            count=len(rows),
            predictions=sum(x["n"] for x in observed),
            width=WIDTH,
            projections=summary,
        ),
    )
    scores = [r["delta"]["KL_answer"] for r in summary.values()]
    exp.log_metrics(
        {
            "rank_probe/min_delta_answer_KL": min(scores),
            "rank_probe/max_delta_answer_KL": max(scores),
            "rank_probe/mean_delta_answer_KL": fmean(scores),
        },
        step=c["steps"],
    )
    return summary
