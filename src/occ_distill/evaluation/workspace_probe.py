"""Isolated CUDA workspace control. Run each mode in a new, otherwise idle process.

Only this diagnostic may try the optional private PyTorch cleanup hook. It runs
after every graph has been destroyed and no model, other thread or client exists.
The inference engine never clears a workspace or changes a global BLAS setting.
"""

import gc
import json
import hashlib
import argparse
from pathlib import Path

import torch

from occ_distill.evaluation.capture_streams import capture_stream


def release():
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return torch.cuda.memory_allocated()


@torch.inference_mode()
def one(batch, weight, *, reuse):
    x = torch.linspace(-1, 1, batch * weight.shape[1], device="cuda", dtype=weight.dtype)
    x = x.view(batch, -1)
    stream = capture_stream() if reuse else torch.cuda.Stream()
    current = torch.cuda.current_stream()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            y = torch.nn.functional.linear(x, weight)
    current.wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    kwargs = {"stream": stream} if reuse else {}
    with torch.cuda.graph(graph, **kwargs):
        y = torch.nn.functional.linear(x, weight)
    outputs = []
    for _ in range(2):
        x.mul_(-1)
        graph.replay()
        outputs.append(y.clone())
    expected = torch.nn.functional.linear(x, weight)
    for result, target in zip(outputs, (-expected, expected), strict=True):
        if not torch.equal(result, target) or not torch.isfinite(result).all():
            raise ValueError("CUDA graph changed a linear result")
    value = hashlib.sha256(torch.stack(outputs).float().cpu().numpy().tobytes()).hexdigest()
    torch.cuda.synchronize()
    graph.reset()
    return value


@torch.inference_mode()
def measure(reuse):
    torch.manual_seed(2926)
    weight = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    start = release()
    rows = []
    for batch in (1, 8, 1, 32, 8, 1, 32, 1):
        output = one(batch, weight, reuse=reuse)
        live = release()
        rows.append(dict(batch=batch, sha256=output, retained=live - start))
    del weight
    after = release()
    cleanup = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    if callable(cleanup):
        cleanup()
        cleared = release()
    else:
        cleared = None
    return dict(
        reuse=reuse,
        gpu=torch.cuda.get_device_name(),
        pytorch=str(torch.__version__),
        cuda=torch.version.cuda,
        start=start,
        captures=rows,
        after=after,
        after_cublas_clear=cleared,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fresh", "reuse"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = measure(args.mode == "reuse")
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
    print(
        args.mode,
        result["gpu"],
        result["pytorch"],
        [r["retained"] for r in result["captures"]],
        result["after"],
        result["after_cublas_clear"],
    )


if __name__ == "__main__":
    main()
