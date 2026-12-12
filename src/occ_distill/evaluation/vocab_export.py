"""Paired table-only intervention on an already measured frozen eight-group export."""

import gc
import re
import math

import torch
import torch.nn.functional as F

from occ_distill.models.tied_vocab import CHUNK, SHAPE, SAVING, FrozenVocabulary, fit, unpack
from occ_distill.evaluation.loader_probe import memory, tensor_hash
from occ_distill.evaluation.capture_streams import capture_stream
from occ_distill.evaluation.fixed_partition import SHAPES
from occ_distill.evaluation.compiled_intervention import verify_layout, compile_export

PARENT = "5e79f84c1cf526f2e80cc98f22e0c58c491a847090de390448bb85257c5817cb"
CONFIG = "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670"
CONTROL_BYTES = 5734357280
SHARED_BYTES = 5339830560
SCENARIOS = (1, 3, 7, 8, 11, 16, 19, 32, 63, 64)
TOLERANCE = 0.003


def validate_vocab(cfg):
    v = cfg["vocabulary"]
    shared = v.get("origin") == 45
    expected_hashes = ["baseline_sha256", "offsets_sha256"]
    if shared:
        from occ_distill.evaluation.shared_export import validate_shared

        validate_shared({k: x for k, x in cfg.items() if k != "vocabulary"})
        expected_hashes.append("calibration_sha256")
    if (
        set(v)
        != {
            "profile",
            "groups",
            "baseline_sha256",
            "offsets_sha256",
            "calibration_sha256" if shared else "layout",
            "origin",
            "mode",
            "shape",
            "tolerance",
        }
        or v["profile"] != "tied_w8"
        or v["mode"] != "symmetric_group64"
        or v["origin"] not in (29, 45)
        or v["groups"] != 8
        or v["shape"] != list(SHAPE)
        or v["tolerance"] != TOLERANCE
        or not all(
            isinstance(v[k], str) and re.fullmatch(r"[0-9a-f]{64}", v[k]) for k in expected_hashes
        )
        or cfg["active_groups"] != list(range(8))
        or cfg["models"]["Loop"] != cfg["models"]["Packed"]
        or cfg["models"]["Loop"]["training.pt"] != PARENT
        or cfg["models"]["Loop"]["folder"] != "annekov_sid_noise_test_26/checkpoints/candidate-256"
        or cfg["teacher_config_sha256"] != CONFIG
        or cfg["compression"] != {"Packed": "shared_866" if shared else "compiled_int8"}
        or list(cfg["models"]) != ["OCC", "Loop", "Packed"]
        or any(k in cfg for k in ("prefix_study", "exam", "placement", "decode_plan"))
        or ("calibration" in cfg) != shared
    ):
        raise ValueError("Invalid vocabulary-only contrast")
    if not shared:
        verify_layout(v["layout"], SHAPES)


def frozen_shared(model, cfg):
    """Rebuild the pinned physical core from its original train-only second moments."""
    from occ_distill.runtime.paths import ROOT
    from occ_distill.evaluation.shared_export import FILE, export_shared
    from occ_distill.evaluation.frozen_student import verified

    required = cfg["vocabulary"]["calibration_sha256"]
    if not FILE.exists():
        src = ROOT.parent / "annekov_sid_noise_test_45/runs/activation-stats.json"
        verified(src, required)
        if FILE.resolve() != FILE:
            raise ValueError("Invalid local calibration destination")
        with FILE.open("xb") as file:
            file.write(src.read_bytes())
    verified(FILE, required)
    base = export_shared(model, {k: x for k, x in cfg.items() if k != "vocabulary"}, details=False)
    if base["calibration_sha256"] != required:
        raise ValueError("New calibration in frozen vocabulary intervention")
    return base


def verify_logits(found, expected):
    if found.shape != expected.shape or found.dtype != expected.dtype or found.ndim != 2:
        raise ValueError("Invalid logit layout")
    residue = (found.float() - expected.float()).norm()
    relative = (residue / expected.float().norm().clamp_min(1.0e-10)).item()
    if not math.isfinite(relative) or relative > TOLERANCE:
        raise ValueError(f"Tied projection differs from same-code reference by {relative}")
    return relative


@torch.inference_mode()
def verify_vocab(table):
    """Check all rows once, then full-vocabulary matmuls and changed-token graph replay."""
    bank, step = table.bank, table.step
    exact = unpack(bank, step)
    device = bank.device
    rng = torch.Generator(device=device).manual_seed(41004)
    for start in range(0, len(bank), CHUNK):
        ids = torch.arange(start, min(start + CHUNK, len(bank)), device=device)
        if not torch.equal(table(ids), exact[start : start + CHUNK]):
            raise ValueError("Lookup mismatch")
    result = []
    for m in SCENARIOS:
        hidden = torch.randn((m, SHAPE[1]), generator=rng, dtype=torch.bfloat16, device=device)
        relative = verify_logits(table.project(hidden), F.linear(hidden, exact))
        result.append(dict(batch=m, relative=relative))
    graphs = []
    stream = capture_stream()
    stream.wait_stream(torch.cuda.current_stream())
    for batch in (1, 8, 32):
        with torch.cuda.stream(stream):
            ids = torch.randint(0, len(bank), (batch, 1), device=device, generator=rng)
            for _ in range(3):
                table.project(table(ids))
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                lookup = table(ids)
                projection = table.project(lookup)
            for change in (1, 2):
                ids.copy_((ids + 401 + change) % len(bank))
                graph.replay()
                if not torch.equal(lookup, exact[ids]):
                    raise ValueError("Graph kept old token rows")
                err = verify_logits(projection[:, 0], F.linear(exact[ids[:, 0]], exact))
                graphs.append(dict(batch=batch, change=change, relative=err))
        finally:
            torch.cuda.synchronize()
            graph.reset()
    return dict(rows=len(bank), direct=result, graphs=graphs)


@torch.inference_mode()
def distortion(source, table):
    total = torch.zeros(3, device=source.weight.device, dtype=torch.float64)
    for i in range(0, source.num_embeddings, CHUNK):
        rows = slice(i, i + CHUNK)
        w = source.weight[rows]
        target = w.float()
        q = unpack(table.bank[rows], table.step[rows]).float()
        naive = unpack(*fit(w, search=False)).float()
        for k, r in enumerate((q - target, naive - target, target)):
            total[k] += r.square().sum(dtype=torch.float64)
    error, direct, energy = total.tolist()
    if not (math.isfinite(sum(total.tolist())) and energy > 0 and error <= direct * 1.00001):
        raise ValueError("Rounded vocabulary regression")
    return dict(error=error, absmax=direct, energy=energy)


@torch.inference_mode()
def export_vocab(model, cfg, label, previous=None):
    """Both arms replay the exact same loop banks, scales and kernel layout."""
    validate_vocab(cfg)
    v = cfg["vocabulary"]
    if label not in ("Loop", "Packed"):
        raise ValueError("The original teacher is not an export")
    shared = v["origin"] == 45
    base = (
        frozen_shared(model, cfg)
        if shared
        else compile_export(model, active=cfg["active_groups"], layout=v["layout"])
    )
    if (
        base["after"] != (SHARED_BYTES if shared else CONTROL_BYTES)
        or base["core_sha256"] != v["baseline_sha256"]
        or base["offsets_sha256"] != v["offsets_sha256"]
        or base.get("layout") != v.get("layout")
    ):
        raise ValueError("Pre-table control differs from pinned INT8 export")
    info = dict(
        baseline=base["core_sha256"],
        offsets=base["offsets_sha256"],
        before=base["after"],
        treatment="shared_control" if shared else "compiled_control",
        after=base["after"],
    )
    if shared:
        info["calibration_sha256"] = base["calibration_sha256"]
    else:
        info["layout"] = base["layout"]
    if label == "Packed":
        if tuple(model.embed_tokens.weight.shape) != SHAPE:
            raise ValueError("Tied table size changed")
        table = FrozenVocabulary(model.embed_tokens, fused=True)
        if previous is None:
            info["distortion"] = distortion(model.embed_tokens, table)
            info["check"] = verify_vocab(table)
        model.embed_tokens = table
        gc.collect()
        torch.cuda.synchronize()
        size = memory(model)
        if info["before"] - size != SAVING:
            raise ValueError("Unreleased source or extra allocated table")
        info.update(
            treatment="shared_tied_w8" if shared else "compiled_tied_w8",
            after=size,
            table_sha256=tensor_hash(table.named_buffers()),
        )
    if previous is not None:
        keys = set(previous) - {"distortion", "check"}
        if set(info) != keys or any(info[k] != previous[k] for k in keys):
            raise ValueError("Deployment changed across suites")
    return info
