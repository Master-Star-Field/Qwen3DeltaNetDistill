"""Replay identical prompts and forced continuations through default and fused kernels."""

import time
import statistics

import torch

from occ_distill.models.loop_delta import LoopLinear
from occ_distill.models.loop_decode import configure


def stats(a, b):
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError("Unpaired logit tensors")
    a, b = a.float(), b.float()
    u = a.log_softmax(-1)
    v = b.log_softmax(-1)
    return dict(
        kl=float((u.exp() * (u - v)).sum(-1).mean()),
        agreement=float(a.argmax(-1).eq(b.argmax(-1)).float().mean()),
        max_abs_logit=float((a - b).abs().max()),
        relative_l2=float((b - a).norm() / a.norm().clamp_min(1e-8)),
    )


@torch.inference_mode()
def validate_projections(model, batch):
    """Check all modified shapes and all offsets before measuring a decode path."""
    from occ_distill.models.loop_decode import project

    checks = []
    rng = torch.Generator(device="cuda").manual_seed(307)
    for layer in model.modules():
        if isinstance(layer, LoopLinear):
            for depth in (1, 2):
                k = layer.weight.shape[1]
                x = torch.randn(batch, 1, k, device="cuda", dtype=torch.bfloat16, generator=rng)
                y = project(
                    x,
                    layer.weight,
                    layer.codes[depth - 1],
                    layer.scales[depth - 1],
                    layer.group_size,
                )
                full = layer.effective(depth)
                oracle = torch.nn.functional.linear(x.float(), full.float()).bfloat16().float()
                native = torch.nn.functional.linear(x, full).float()
                if not torch.isfinite(y).all():
                    raise ValueError("Nonfinite projection")
                scale = oracle.norm().clamp_min(1e-8)
                checks.append(
                    (
                        float((oracle - y.float()).norm() / scale),
                        float((oracle - native).norm() / scale),
                    )
                )
    if not checks:
        raise ValueError("Missing depth offsets")
    return {
        "fused_relative_l2": max(k for k, _ in checks),
        "native_relative_l2": max(v for _, v in checks),
        "tested": len(checks),
    }


@torch.inference_mode()
def replay(engine, inputs, continuation, pad, fused, repeats):
    engine.release_batch()
    configure(engine.model, [len(inputs)] if fused else [])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    engine.prefill(inputs, len(continuation) + 1, pad)
    engine.capture()
    for x in continuation:
        engine.step(x)
    torch.cuda.synchronize()
    capture_peak = torch.cuda.max_memory_allocated()
    timings = []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeats):
        engine.prefill(inputs, len(continuation) + 1, pad)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for x in continuation:
            engine.step(x)
        torch.cuda.synchronize()
        timings.append((time.perf_counter() - started) * 1000 / len(continuation))
    live_peak = torch.cuda.max_memory_allocated()
    engine.prefill(inputs, len(continuation) + 1, pad)
    samples = []
    for i, x in enumerate(continuation):
        logits = engine.step(x)
        if i in (0, 7, 15, 31, len(continuation) - 1):
            samples.append(logits.clone())
    metrics = dict(
        ms=statistics.median(timings),
        samples_ms=timings,
        init_peak_bytes=capture_peak,
        live_peak_bytes=live_peak,
    )
    engine.release_batch()
    return metrics, torch.cat(samples)


@torch.inference_mode()
def compare(engine, encoded, pad):
    sequence = [i for _, ids in encoded[:100] for i in ids]
    results = {}
    for batch in (1, 8, 32):
        # Do not use any of the scored benchmark stimuli as a tuning sample.
        prompts = [sequence[i * 91 : i * 91 + 512] for i in range(batch)]
        continuation = [sequence[i * 91 + 512 : i * 91 + 576] for i in range(batch)]
        if any(len(s) != 512 for s in prompts) or any(len(s) != 64 for s in continuation):
            raise ValueError("Insufficient independent probe tokens")
        tokens = torch.tensor(continuation, device="cuda").T.contiguous().unsqueeze(-1)
        steps = list(tokens.unbind())
        check = validate_projections(engine.model, batch)
        if check["fused_relative_l2"] > 0.002:
            results[batch] = dict(projections=check, eligible=False)
            continue
        profiles = {False: [], True: []}
        comparison = []
        for order in ((False, True), (True, False)):
            values = {}
            for fused in order:
                row, logits = replay(engine, prompts, steps, pad, fused, 5)
                profiles[fused].append(row)
                values[fused] = logits.cpu()
                del logits
            for a, b in zip(values[False].split(8), values[True].split(8), strict=True):
                comparison.append(stats(a.cuda(), b.cuda()))

        def med(flag, values=profiles):
            return statistics.median(v for r in values[flag] for v in r["samples_ms"])

        speedup = med(False) / med(True)
        kl = statistics.mean(r["kl"] for r in comparison)
        agreement = statistics.mean(r["agreement"] for r in comparison)
        results[batch] = dict(
            projections=check,
            native=profiles[False],
            fused=profiles[True],
            logit_stats=comparison,
            speedup=speedup,
            kl=kl,
            agreement=agreement,
            eligible=speedup > 1.05 and kl < 0.0005 and agreement >= 0.98,
        )
    configure(engine.model)
    return results
