"""Compare student checkpoint loading in fresh, independent processes.

One legacy shape template per group versus no original projections on the GPU.
Digest actual parameter and buffer bytes after measuring the allocator peaks.
A failure to reproduce outputs makes the fast path ineligible.
"""

import gc
import json
import hashlib
import argparse
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.paths import ROOT
from occ_distill.runtime.events import emit
from occ_distill.models.loop_delta import LoopDeltaDecoder
from occ_distill.data.holdout_guard import digest
from occ_distill.evaluation.paired_reasoning import read, identities


def tensor_hash(items):
    output = hashlib.sha256()
    for name, value in sorted(items, key=lambda pair: pair[0]):
        if value.is_meta or value.layout != torch.strided:
            raise ValueError(f"Unmaterialized tensor {name}")
        hdr = json.dumps(
            [name, list(value.shape), str(value.dtype)], separators=(",", ":")
        ).encode()
        output.update(len(hdr).to_bytes(4, "little"))
        output.update(hdr)
        raw = value.detach().reshape(-1).view(torch.uint8)
        for part in raw.split(8 * 2**20):
            output.update(part.cpu().contiguous().numpy().tobytes())
    return output.hexdigest()


def memory(model):
    tensors = list(model.parameters()) + list(model.buffers())
    if not tensors or not all(v.is_cuda for v in tensors):
        raise ValueError("A model tensor is missing from the GPU")
    unique = {v.untyped_storage().data_ptr(): v.untyped_storage().nbytes() for v in tensors}
    return sum(unique.values())


@torch.inference_mode()
def trace(engine):
    # Independent random token IDs are used only for numerical equivalence.
    rng = torch.Generator(device="cpu").manual_seed(13784)
    prompts = [torch.randint(1, 20000, (k,), generator=rng).tolist() for k in (127, 251, 513)]
    logits = engine.prefill(prompts, 24, 0)
    engine.capture()
    outputs = []
    tokens = []
    for step in range(24):
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite test logits")
        if step in (0, 1, 7, 15, 23):
            outputs.append((str(step), logits.clone()))
        next_id = logits.argmax(-1)
        tokens.append(next_id.tolist())
        if step + 1 < 24:
            logits = engine.step(next_id[:, None])
    return dict(prompt=digest(prompts), greedy=tokens, logits=tensor_hash(outputs))


def compare(old, new):
    if old["mode"] != "native" or new["mode"] != "compact":
        raise ValueError("Need the original and the compact process")
    for record in [old, new]:
        if (
            not 0 <= record["before"] < 64 * 2**20
            or not 0 < record["weight_bytes"] <= record["after"] <= record["peak"]
        ):
            raise ValueError("Non-isolated load")
        if len(record["trace"]["greedy"]) != 24 or any(
            len(v) != 3 for v in record["trace"]["greedy"]
        ):
            raise ValueError("Incomplete continuation")
    equal = {
        k: old[k] == new[k]
        for k in (
            "checkpoint",
            "gpu",
            "torch",
            "cuda",
            "weight_bytes",
            "parameters",
            "buffers",
            "groups",
            "trace",
        )
    }
    saving = old["peak"] - new["peak"]
    return dict(
        match=equal,
        peak_saved_bytes=saving,
        eligible=all(equal.values()) and saving > 0 and new["after"] <= old["after"] + 2**20,
    )


def probe(cfg, mode):
    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity

    checkpoint = cfg["models"]["Loop"]
    folders = identities(
        {"active_groups": cfg["active_groups"], "models": {"OCC": None, "Loop": checkpoint}},
        ROOT.parent,
    )
    location = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(location, cfg)
    torch.set_num_threads(8)
    torch.manual_seed(2926)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    engine = Engine(ROOT, group="Full", checkpoint=folders["Loop"], compact_loop=mode == "compact")
    try:
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        gc.collect()
        after = torch.cuda.memory_allocated()
        layers = [layer for layer in engine.model.layers if isinstance(layer, LoopDeltaDecoder)]
        if [x.layer_idx for x in layers] != [4 * g for g in cfg["active_groups"]]:
            raise ValueError("Wrong student")
        result = dict(
            mode=mode,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            checkpoint=checkpoint["training.pt"],
            before=before,
            after=after,
            peak=peak,
            groups=[(layer.layer_idx, layer.schedule, layer.geometry) for layer in layers],
            weight_bytes=memory(engine.model),
            parameters=tensor_hash(engine.model.named_parameters()),
            buffers=tensor_hash(engine.model.named_buffers()),
            trace=trace(engine),
        )
        return result
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--mode", choices=("native", "compact"), required=True)
    args = parser.parse_args()
    tracking.start("loading-" + args.mode)
    try:
        result = probe(read(args.profile), args.mode)
        folder = ROOT / "runs"
        path = folder / f"loader-{args.mode}.json"
        atomic_json(path, result)
        values = {}
        if args.mode == "compact":
            pair = compare(read(folder / "loader-native.json"), read(path))
            atomic_json(folder / "loader-audit.json", pair)
            values = dict(saved_mib=pair["peak_saved_bytes"] / 2**20, eligible=pair["eligible"])
        emit(
            "loader_test",
            step=1,
            mode=args.mode,
            peak_mib=result["peak"] / 2**20,
            after_mib=result["after"] / 2**20,
            **values,
        )
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
