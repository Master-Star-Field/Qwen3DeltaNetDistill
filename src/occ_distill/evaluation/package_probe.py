"""Write the selected deployment and independently load and verify it on the allocated GPU."""

import gc
import time
import argparse
import platform
from pathlib import Path
from importlib.metadata import PackageNotFoundError, version

import torch

from occ_distill.runtime import tracking
from occ_distill.evaluation import package_io, frozen_student
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.evaluation.loader_probe import memory, tensor_hash
from occ_distill.evaluation.paired_reasoning import read, identities

WIDTHS = ((511,), (127, 251, 513), (270, 333, 381, 420, 441, 461, 492, 525))
STEPS = 24


def validate(cfg):
    frozen_student.validate_parent(cfg)
    policy = cfg["selection"]
    if (
        list(cfg["models"]) != ["OCC", "Loop"]
        or cfg["controls"] != {}
        or not frozen_student.digest(policy["sha256"])
        or policy["cache"] not in package_io.CACHE
        or not frozen_student.selected_runtime(cfg["frozen"], policy)
        or set(policy) != {"sha256", "candidate", "cache"}
        or any(
            k in cfg
            for k in ("unseen", "compression", "exam", "runtime", "calibration", "decode_plan")
        )
    ):
        raise ValueError("Invalid export selection")


@torch.inference_mode()
def probe(engine, pad):
    rng = torch.Generator().manual_seed(50771)
    rows = []
    for lengths in WIDTHS:
        engine.release_batch()
        prompts = [torch.randint(1, 20000, (k,), generator=rng).tolist() for k in lengths]
        logits = engine.prefill(prompts, STEPS, pad)
        engine.capture()
        sequence = []
        vectors = []
        for i in range(STEPS):
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite logits")
            token = logits.argmax(-1)
            if i in (0, 1, 7, 15, 23):
                vectors.append((str(i), logits.cpu().clone()))
            sequence.append(token.cpu().tolist())
            if i + 1 < STEPS:
                logits = engine.step(token[:, None])
        rows.append(dict(lengths=list(lengths), sequence=sequence, logits=tensor_hash(vectors)))
    return rows


def library_versions():
    # Keep version strings only. Installed locations and environment variables
    # are not reproducibility inputs.
    libraries = {"python": platform.python_version(), "cuda": str(torch.version.cuda)}
    for dist in (
        "torch",
        "transformers",
        "safetensors",
        "tokenizers",
        "triton",
        "flash-linear-attention",
        "fla-core",
        "einops",
        "numpy",
    ):
        try:
            libraries[dist] = version(dist)
        except PackageNotFoundError:
            continue
    return libraries


def summary(loaded, elapsed, weight, phase):
    return dict(
        phase=phase,
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        libraries=library_versions(),
        sec=elapsed,
        peak=torch.cuda.max_memory_allocated(),
        live=torch.cuda.memory_allocated(),
        weights=weight,
        loaded=loaded,
    )


def compare(old, new):
    if (
        old["device"] != new["device"]
        or old["torch"] != new["torch"]
        or old["libraries"] != new["libraries"]
        or old["phase"] != "write"
        or new["phase"] != "load"
        or old["weights"] != new["weights"]
        or old["manifest"] != new["manifest"]
        or not frozen_student.digest(old["manifest"])
        or old["tensor_sha256"] != new["tensor_sha256"]
        or not frozen_student.digest(old["tensor_sha256"])
    ):
        raise ValueError("Package hash, memory or hardware changed")
    for record in (old, new):
        if not (
            0 < record["weights"] <= record["live"] <= record["peak"]
            and 0 < record["loaded"] <= record["peak"]
            and record["sec"] > 0
        ):
            raise ValueError("Invalid memory receipts")
        for r, lens in zip(record["trace"], WIDTHS, strict=True):
            if (
                r["lengths"] != list(lens)
                or not frozen_student.digest(r["logits"])
                or len(r["sequence"]) != STEPS
                or any(
                    len(s) != len(lens) or any(type(t) is not int or not 0 <= t < 248320 for t in s)
                    for s in r["sequence"]
                )
            ):
                raise ValueError("Incomplete inference test")
    if old["trace"] != new["trace"]:
        raise ValueError("Saved deployment does not reproduce greedy sequences and logits")
    return dict(
        same_logits=True,
        same_tokens=True,
        peak_saved=old["peak"] - new["peak"],
        sequences=sum(map(len, WIDTHS)),
        tokens=sum(map(len, WIDTHS)) * STEPS,
    )


def run(cfg, phase):
    validate(cfg)
    folder = ROOT / "deployment"
    output = ROOT / "runs"
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.memory_allocated():
        raise ValueError("A fresh process is required")
    if phase == "write":
        from transformers import AutoTokenizer

        from occ_distill.training.loop_recovery import source_identity
        from occ_distill.evaluation.unseen_final import packed_engine

        source = Path((output / "model-path.txt").read_text().strip())
        source_identity(source, cfg)
        frozen_student.source_profile(cfg, ROOT.parent)
        parent = identities(cfg, ROOT.parent)["Loop"]
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        pad = tokenizer.pad_token_id
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        engine = packed_engine(cfg, ROOT, parent)
        loaded = torch.cuda.max_memory_allocated()
        frozen_student.replay(engine.model, cfg)
        torch.cuda.synchronize()
        gc.collect()
        info = summary(loaded, time.perf_counter() - start, memory(engine.model), phase)
        pin = package_io.export(
            folder,
            engine.model,
            source,
            cfg,
            tokenizer,
            cache=cfg["selection"]["cache"],
            prefill=engine.prefill_tokens,
            selection=cfg["selection"]["sha256"],
        )
        meta = package_io.verify_files(folder, pin)
        if meta["tensor_sha256"] != tensor_hash(package_io.tensors(engine.model).items()):
            raise ValueError("Device bytes changed during export")
        atomic_json(output / "deployment-manifest.json", meta)
        step = 1
    elif phase == "load":
        old = read(output / "loader-package.json")
        pin = old["manifest"]
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        model, meta = package_io.load(folder, pin)
        pad = meta["vocab"]["pad"]
        engine = package_io.runtime(model, meta)
        torch.cuda.synchronize()
        gc.collect()
        info = summary(
            torch.cuda.max_memory_allocated(), time.perf_counter() - start, memory(model), phase
        )
        step = 2
    else:
        raise ValueError("Unsupported phase")
    if (
        meta["frozen"] != cfg["frozen"]
        or meta["selection"] != cfg["selection"]["sha256"]
        or meta["cache"] != cfg["selection"]["cache"]
    ):
        raise ValueError("Different deployment selection")
    try:
        info.update(manifest=pin, tensor_sha256=meta["tensor_sha256"], trace=probe(engine, pad))
    finally:
        engine.close()
    emit(
        "probe_progress",
        step=step,
        model=phase,
        peak_gib=info["peak"] / 2**30,
        weights_gib=info["weights"] / 2**30,
        load_seconds=info["sec"],
    )
    if phase == "write":
        atomic_json(output / "loader-package.json", info)
        return
    atomic_json(output / "loader-direct.json", info)
    result = compare(old, info)
    if sha256(folder / "manifest.json") != pin:
        raise ValueError("Changed manifest")
    atomic_json(
        output / "probe-results.json",
        dict(comparison=result, manifest=pin, selection=cfg["selection"]),
    )
    with (folder / "READY").open("x", encoding="ascii") as f:
        f.write(pin + "\n")
    emit("probe_complete", step=step, examples=result["sequences"], **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=["write", "load"])
    args = parser.parse_args()
    tracking.start("package-" + args.phase)
    try:
        run(read(args.profile), args.phase)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
