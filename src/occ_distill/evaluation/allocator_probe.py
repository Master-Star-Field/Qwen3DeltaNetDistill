"""Attribute active allocations in the current CUDA process after releasing an engine.

Keep only sizes, counts and function names. Do not retain addresses, full stacks,
workspace paths or references to tensors in the report. Tracing is disabled for timings.
"""

import re
from collections import Counter

import torch


def enable_trace(enabled):
    history = getattr(torch.cuda.memory, "_record_memory_history", None)
    if not callable(history):
        return "unsupported"
    try:
        if enabled:
            history(enabled="state", context="state", stacks="python")
        else:
            history(enabled=None)
    except (RuntimeError, ValueError, TypeError) as error:
        return type(error).__name__
    return "on" if enabled else "off"


def classify(blocks, device):
    groups = Counter()
    for segment in blocks:
        if segment["device"] != device:
            continue
        for block in segment["blocks"]:
            if block["state"] not in ("active_allocated", "active_awaiting_free"):
                continue
            frames = [
                str(frame["name"])[:72]
                for frame in block.get("frames", [])
                if re.fullmatch(r"[a-zA-Z_<>][a-zA-Z_0-9.<>]*", str(frame.get("name", "")))
            ][:8]
            key = (block["state"], block["size"], tuple(frames))
            groups[key] += 1
    rows = []
    for (state, size, stack), count in groups.items():
        rows.append(
            dict(
                state=state,
                block_bytes=size,
                count=count,
                bytes=count * size,
                functions=list(stack),
            )
        )
    rows.sort(key=lambda row: -row["bytes"])
    return dict(
        active_bytes=sum(r["bytes"] for r in rows),
        total_groups=len(rows),
        largest=rows[:20],
    )


def snapshot():
    torch.cuda.synchronize()
    stats = dict(
        allocated=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
    )
    try:
        info = classify(torch.cuda.memory_snapshot(), torch.cuda.current_device())
        return {**stats, **info}
    except (RuntimeError, KeyError, TypeError, AttributeError) as error:
        return {**stats, "no_snapshot": type(error).__name__}


@torch.inference_mode()
def trace_batches(engine, encoded, pad):
    """Recreate graph releases outside the timed study. Reuse an independent sequence."""
    sequence = [v for _, prompt in encoded[:100] for v in prompt][:513]
    if len(sequence) != 513:
        raise ValueError("Too few independent tokens for the cache control")
    engine.release_batch()
    rows = []
    for batch in (1, 8, 1):
        torch.cuda.empty_cache()
        before = torch.cuda.memory_allocated()
        engine.prefill([sequence[:-1]] * batch, 2, pad)
        engine.capture()
        engine.step(torch.full((batch, 1), sequence[-1], dtype=torch.long, device="cuda"))
        with_graph = torch.cuda.memory_allocated()
        engine.release_batch()
        torch.cuda.empty_cache()
        rows.append(dict(batch=batch, before=before, with_graph=with_graph, released=snapshot()))
    return rows
