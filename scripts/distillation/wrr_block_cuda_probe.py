"""Profile isolated BF16 WRR layers at OCC dimensions without model weights."""

import gc
import json
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from occ_distill.models.full_width import FullWidthDecoder


class Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(2560, 9216, bias=False)
        self.up = nn.Linear(2560, 9216, bias=False)
        self.down = nn.Linear(9216, 2560, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


def make_block():
    native = SimpleNamespace(
        layer_idx=0,
        num_k_heads=16,
        num_v_heads=32,
        head_k_dim=128,
        head_v_dim=128,
        in_proj_qkv=nn.Linear(2560, 8192, bias=False),
        in_proj_z=nn.Linear(2560, 4096, bias=False),
        in_proj_a=nn.Linear(2560, 32, bias=False),
        in_proj_b=nn.Linear(2560, 32, bias=False),
        out_proj=nn.Linear(4096, 2560, bias=False),
    )
    source = SimpleNamespace(
        linear_attn=native,
        input_layernorm=nn.RMSNorm(2560),
        post_attention_layernorm=nn.RMSNorm(2560),
        mlp=Mlp(),
    )
    return FullWidthDecoder(source, "wrr").to(device="cuda", dtype=torch.bfloat16).eval()


def report(phase, mode, batch, length, baseline):
    torch.cuda.synchronize()
    stats = dict(
        phase=phase,
        mode=mode,
        batch=batch,
        length=length,
        live_extra=torch.cuda.memory_allocated() - baseline,
        peak_extra=torch.cuda.max_memory_allocated() - baseline,
    )
    print(json.dumps(stats), flush=True)


@torch.inference_mode()
def profile_prefill_chunks(block):
    block.set_wrr_depth()
    batch, length = 8, 512
    hidden = torch.randn(batch, length, 2560, device="cuda", dtype=torch.bfloat16)
    valid = torch.arange(length, device="cuda")[None, :] >= (
        17 * torch.arange(batch, device="cuda")[:, None]
    )
    reference = None
    for chunksize in (512, 256, 128, 64):
        memory, history = block.allocate_state(batch, hidden.device, torch.float32)
        cache = SimpleNamespace(decode=False, recurrent={0: memory}, conv={0: history})
        output = torch.empty_like(hidden)
        samples, peaks = [], []
        for iteration in range(6):
            memory.zero_()
            history.zero_()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            start = perf_counter()
            for offset in range(0, length, chunksize):
                end = offset + chunksize
                output[:, offset:end].copy_(
                    block(hidden[:, offset:end], attention_mask=valid[:, offset:end], cache=cache)
                )
            torch.cuda.synchronize()
            if iteration:
                samples.append(1000 * (perf_counter() - start))
                peaks.append(torch.cuda.max_memory_allocated() - baseline)
        if reference is None:
            reference = output.clone(), memory.clone(), history.clone()
        else:
            for current, expected in zip((output, memory, history), reference, strict=True):
                torch.testing.assert_close(current, expected, atol=0.016, rtol=0.016)
        print(
            json.dumps(
                dict(
                    phase="chunk_sweep",
                    batch=batch,
                    length=length,
                    chunk=chunksize,
                    prefill_ms=median(samples),
                    peak_extra=max(peaks),
                )
            ),
            flush=True,
        )


@torch.inference_mode()
def main():
    torch.manual_seed(2926)
    block = make_block()
    optimized = block.wrr_decode
    tokens = torch.randn(8, 1, 2560, device="cuda", dtype=torch.bfloat16)
    memory, history = block.allocate_state(8, tokens.device, torch.float32)
    memory.normal_(std=0.01)
    history.normal_(std=0.01)
    valid = (torch.arange(8, device="cuda") % 2 == 0)[:, None]
    old = block.multiple_actions(tokens, memory, history, valid)
    new = optimized(tokens, memory, history, valid)
    for expected, actual in zip(old, new, strict=True):
        torch.testing.assert_close(actual, expected, atol=0.016, rtol=0.016)
    print(json.dumps({"decode_parity": True, "device": torch.cuda.get_device_name(0)}))
    del old, new, tokens, memory, history, valid
    for mode, decode, reads in (
        ("original", block.multiple_actions, 2),
        ("q_only", optimized, 2),
        ("one_extra_read", optimized, 1),
    ):
        block.set_wrr_depth(reads)
        block.wrr_decode = decode
        for batch, length in ((1, 512), (1, 2048), (8, 512)):
            hidden = torch.randn(batch, length, 2560, device="cuda", dtype=torch.bfloat16)
            memory, history = block.allocate_state(batch, hidden.device, torch.float32)
            cache = SimpleNamespace(decode=False, recurrent={0: memory}, conv={0: history})
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            result = block(hidden, cache=cache)
            report("prefill", mode, batch, length, baseline)
            del result
            step = hidden[:, :1].contiguous()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    result = block(step, cache=cache)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            del result
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = block(step, cache=cache)
            report("capture", mode, batch, length, baseline)
            graph.replay()
            report("decode", mode, batch, length, baseline)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(100):
                graph.replay()
            end.record()
            end.synchronize()
            print(
                json.dumps(
                    dict(
                        mode=mode,
                        batch=batch,
                        length=length,
                        decode_ms=start.elapsed_time(end) / 100,
                    )
                ),
                flush=True,
            )
            del graph, result, cache, memory, history, hidden, step, stream
            gc.collect()
            torch.cuda.empty_cache()

    modes = [
        ("eager_full", 2, None),
        ("eager_fixed_short", 1, None),
        ("eager_adaptive_always_short", 2, 1e6),
    ]
    block.wrr_decode = optimized
    profile_prefill_chunks(block)
    for batch in (1, 8):
        token = torch.randn(batch, 1, 2560, device="cuda", dtype=torch.bfloat16)
        timings = {name: [] for name, _, _ in modes}
        for index in range(6):
            offset = index % len(modes)
            for label, reads, threshold in modes[offset:] + modes[:offset]:
                block.wrr_decode = optimized
                block.set_wrr_depth(reads, halt_rms=threshold)
                memory, history = block.allocate_state(batch, token.device, torch.float32)
                cache = SimpleNamespace(decode=True, recurrent={0: memory}, conv={0: history})
                for _ in range(10):
                    block(token, cache=cache)
                torch.cuda.synchronize()
                start = perf_counter()
                for _ in range(50):
                    block(token, cache=cache)
                torch.cuda.synchronize()
                timings[label].append(1000 * (perf_counter() - start) / 50)
        for label, samples in timings.items():
            print(
                json.dumps(
                    dict(
                        mode=label,
                        batch=batch,
                        decode_ms=median(samples),
                        min_ms=min(samples),
                        max_ms=max(samples),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
