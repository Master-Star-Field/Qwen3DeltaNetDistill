"""Verify the frozen prefix decode path before loading a benchmark model."""

import math

import torch

from occ_distill.evaluation.kv_prefix import Prefix, PrefixArena
from occ_distill.evaluation.prefix_attention import expanded, partitioned

# batch, KV heads, queries per head, width, prompt, reserved capacity, prefill tile
CASES = (
    (1, 2, 4, 128, 64, 71, 64),
    (2, 2, 4, 128, 65, 258, 64),
    (2, 2, 4, 256, 191, 320, 128),
    (2, 2, 4, 256, 385, 768, 128),
    (2, 4, 4, 256, 2048, 2304, 2048),
    (2, 4, 4, 256, 32768, 33024, 2048),
)
RELATIVE_LIMIT = 0.009
MAXIMUM_LIMIT = 0.035


def differences(obs, reference):
    if obs.shape != reference.shape or obs.dtype != reference.dtype:
        raise ValueError("Incompatible decoder output")
    delta = (obs.float() - reference.float()).flatten(1)
    worst = delta.abs().max().item()
    ratio = (
        (delta.norm(dim=1) / reference.float().flatten(1).norm(dim=1).clamp_min(1e-9)).max().item()
    )
    if not math.isfinite(worst + ratio) or ratio > RELATIVE_LIMIT or worst > MAXIMUM_LIMIT:
        raise ArithmeticError(f"Incorrect fused attention rel={ratio} max={worst}")
    return {"relative": ratio, "maximum": worst}


def case(shape, method, device, generator, *, fixed_workspace=False):
    b, h, r, d, n, t, tile = shape

    def random(*size):
        return torch.randn(*size, device=device, dtype=torch.bfloat16, generator=generator)

    prefix = Prefix(b, h, t, d, n, tile, device)
    arena = PrefixArena() if fixed_workspace else None
    left = torch.tensor([0] if b == 1 else [0, n - 11], dtype=torch.long, device=device)
    for begin in range(0, n, tile):
        k, v = random(2, b, h, min(n - begin, tile), d).unbind()
        history = prefix.prefill(k, v, begin, left, arena=arena)
        if begin + tile >= n:
            for a in range(0, begin, tile):
                ref = prefix.packed.decode(a, a + tile)
                for actual, expected in zip(history, ref, strict=True):
                    if not torch.equal(
                        actual[:, :, a : a + tile].view(torch.int16), expected.view(torch.int16)
                    ):
                        raise ArithmeticError("Closed prefix differs from tiled FP32 expansion")
            for actual, expected in zip(history, (k, v), strict=True):
                if not torch.equal(actual[:, :, begin:], expected):
                    raise ArithmeticError("The live tile has changed")
        del history
    if arena is not None:
        arena.release()
        if arena.live or arena.peak != (b * h * d * n * 4 if n > tile else 0):
            raise ArithmeticError("Incorrect prefill arena footprint")
    q = random(b, h * r, 1, d)
    key, value = random(2, b, h, 1, d).unbind()
    position = torch.tensor([n], device=device)
    full = torch.arange(t, device=device)
    scale = 1 / math.sqrt(d)

    def inputs():
        prefix.append(key, value, position)
        return ((full >= left[:, None]) & (full <= position))[:, None, None, :]

    def forward():
        return method(q, prefix, inputs(), scale)

    # Compilation is kept outside graph capture. During replay the query,
    # selected column and valid tail change without updating the graph.
    mask = inputs()
    before = forward()
    ref = expanded(q, prefix, mask, scale)
    result = dict(
        shape=list(shape),
        pre=differences(before, ref),
        split=differences(before, partitioned(q, prefix, mask, scale, part=512)),
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = forward()
    for i in [1, 2]:
        position.add_(1)
        key.copy_(random(b, h, 1, d))
        value.copy_(random(b, h, 1, d))
        q.copy_(random(b, h * r, 1, d))
        graph.replay()
        mask = ((full >= left[:, None]) & (full <= position))[:, None, None, :]
        if not torch.equal(
            prefix.tail[0][:, :, n + i - prefix.end : n + i + 1 - prefix.end], key
        ) or not torch.equal(
            prefix.tail[1][:, :, n + i - prefix.end : n + i + 1 - prefix.end], value
        ):
            raise ArithmeticError("CUDA graph wrote the wrong tail column")
        result["replay" + str(i)] = differences(out, expanded(q, prefix, mask, scale))
    return result


@torch.inference_mode()
def verify(method=None, *, fixed_workspace=False):
    if method is None:
        from occ_distill.evaluation.prefix_kernel import decode

        method = decode
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(41903)
    rows = []
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for shape in CASES:
            rows.append(case(shape, method, device, generator, fixed_workspace=fixed_workspace))
            print("Packed attention verified", shape, flush=True)
    stream.synchronize()
    return dict(
        rows=rows,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        fixed_workspace=fixed_workspace,
        relative_limit=RELATIVE_LIMIT,
        maximum_limit=MAXIMUM_LIMIT,
    )
