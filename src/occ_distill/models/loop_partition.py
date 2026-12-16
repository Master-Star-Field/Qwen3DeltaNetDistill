"""Opt-in decode layouts for one frozen Loop projection. No checkpoint changes."""

from typing import NamedTuple
from contextlib import contextmanager
from contextvars import ContextVar

import torch

from occ_distill.models.loop_decode import dispatch_shape

_PLAN = ContextVar("loop_projection_plan", default=None)


class Layout(NamedTuple):
    rows: int
    columns: int
    shards: int
    warps: int


VECTOR = {
    "row1": Layout(1, 2048, 1, 4),
    "row2": Layout(2, 1024, 1, 4),
    "row4": Layout(4, 1024, 1, 4),
    "row8": Layout(8, 512, 1, 4),
}
MATRIX = {
    "n16": Layout(16, 128, 1, 2),
    "n32": Layout(32, 128, 1, 4),
    "n32s2": Layout(32, 64, 2, 2),
    "n32s4": Layout(32, 64, 4, 2),
    "n32s8": Layout(32, 64, 8, 2),
    "n64s4": Layout(64, 64, 4, 4),
    "n64s8": Layout(64, 64, 8, 4),
}


def layouts(batch):
    if batch not in (1, 8, 32):
        raise ValueError("Unsupported decode batch")
    return VECTOR if batch == 1 else MATRIX


def scratch_bytes(batch, rows, layout):
    return 0 if layout.shards == 1 else 4 * batch * rows * layout.shards


def permitted(batch, rows, columns, group, name):
    if group != 64 or columns % group or rows <= 0 or columns <= 0:
        return False
    if name in ("native", "legacy"):
        return batch in (1, 8, 32)
    spec = layouts(batch).get(name)
    return bool(
        spec
        and spec.columns % group == 0
        and spec.columns * spec.shards <= columns
        and scratch_bytes(batch, rows, spec) < 2 * rows * columns
    )


@contextmanager
def selected(plan):
    """Plan is a private copy keyed by (batch, rows, columns, group)."""
    if not plan or any(not permitted(*key, name) for key, name in plan.items()):
        raise ValueError("Invalid decode plan")
    token = _PLAN.set(dict(plan))
    try:
        yield
    finally:
        _PLAN.reset(token)


def active(batch, rows, columns, group):
    plan = _PLAN.get()
    if plan is None:
        return "legacy"
    return plan[(batch, rows, columns, group)]


def portable_partition(x, core, codes, scales, group, layout):
    """Test the exact shard indexing and staged FP32 reduction without Triton."""
    m, n, k = dispatch_shape(x, core, codes, scales, group)
    width = layout.columns
    if width % group or width < group or layout.shards < 1:
        raise ValueError("Keep complete scale groups")
    partial = torch.zeros((layout.shards, m, n), device=x.device, dtype=torch.float32)
    for shard in range(layout.shards):
        for start in range(shard * width, k, width * layout.shards):
            end = min(start + width, k)
            co = codes[:, start:end].reshape(n, -1, group).float()
            delta = co * scales[:, start // group : end // group, None].float()
            rounded = (core[:, start:end].float() + delta.reshape(n, -1)).bfloat16()
            partial[shard] += x[:, 0, start:end].float() @ rounded.float().T
    return partial.sum(0).bfloat16()[:, None]


def specialized(x, core, codes, scales, group, name):
    from occ_distill.models.loop_partition_kernel import launch

    batch, n, k = dispatch_shape(x, core, codes, scales, group)
    if not (x.is_cuda and torch.is_inference_mode_enabled()):
        raise RuntimeError("The projection is inference-only")
    if not permitted(batch, n, k, group, name) or name in ("legacy", "native"):
        raise ValueError("Unsupported partition")
    return launch(x.contiguous(), core, codes, scales, group, layouts(batch)[name])
