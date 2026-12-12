"""Calibrate a frozen projection layout on random vectors before seeing benchmark results.

A new copy of the exact parent is recompiled in each process. Replay the plan
without optimizing on real prompts or reading any score. No changes to training.
"""

import gc
import math
import statistics
from collections import defaultdict

import torch

from occ_distill.models.loop_delta import LoopLinear, LoopDeltaDecoder
from occ_distill.models.loop_compiled import CompiledProjection, project, materialize
from occ_distill.models.loop_partition import layouts, permitted, scratch_bytes
from occ_distill.evaluation.loader_probe import memory, tensor_hash
from occ_distill.evaluation.partition_probe import choose, time_calls
from occ_distill.evaluation.core_intervention import LAYER_IDS, COORDINATES, bases, offset_digest

BATCHES = (1, 8, 32)
SAVED = COORDINATES * 66 // 64


def verify_layout(entries, geometry):
    """The replay plan is complete, unique and executable on the actual shapes."""
    want = {(batch, n, k, 64) for n, k in geometry for batch in BATCHES}
    got = {}
    for entry in entries:
        key = tuple(entry["key"])
        name = entry["selected"]
        if key in got or key not in want or name == "legacy" or not permitted(*key, name):
            raise ValueError("Invalid compiled plan")
        got[key] = name
    if got.keys() != want or not want:
        raise ValueError("Missing compiled shape")
    return got


def validate_screen(rows):
    for entry in rows:
        key = entry["key"]
        batch, n, k, _ = key
        expected = {"native_first", "native_last"} | {
            x for x in layouts(batch) if permitted(*key, x)
        }
        profile = entry["profile"]
        if expected != set(profile):
            raise ValueError("Incomplete candidates")
        for record in profile.values():
            error = record["relative_l2"]
            samples = record.get("samples_us", [])
            if not math.isfinite(error) or error < 0 or record["valid"] != (error <= 0.002):
                raise ValueError("Invalid reconstruction evidence")
            if not record["valid"]:
                if samples or "us" in record:
                    raise ValueError("Invalid timed projection")
                continue
            if (
                len(samples) != 5
                or not all(math.isfinite(x) and x > 0 for x in samples)
                or statistics.median(samples) != record["us"]
            ):
                raise ValueError("Invalid kernel timing")
        if not all(profile[x]["valid"] for x in ("native_first", "native_last")):
            raise ValueError("Invalid native reference")
        selected = choose(profile)
        scratch = 0 if selected == "native" else scratch_bytes(batch, n, layouts(batch)[selected])
        if (
            entry["selected"] != selected
            or entry["scratch_bytes"] != scratch
            or scratch >= 2 * n * k
        ):
            raise ValueError("Unreproducible selection")


def profile_one(group, name):
    def compute(x, proj, depth):
        if hasattr(proj, "word"):
            from occ_distill.models.loop_lowbits import project as lowbits

            return lowbits(x, proj.word, proj.step, depth, name)
        return project(x, proj.bank[depth], proj.step, name)

    errors = []
    for x, proj, depth, reference in group:
        got = compute(x, proj, depth).float()
        rel = float((got - reference).norm() / reference.norm().clamp_min(1.0e-8))
        if not math.isfinite(rel):
            raise ValueError("Nonfinite projection")
        errors.append(rel)
    error = max(errors)
    if error > 0.002:
        if name == "native":
            raise ValueError("Native decode outside numerical tolerance")
        return {"valid": False, "relative_l2": error}
    samples = time_calls(group, 12, operation=compute)
    return dict(valid=True, relative_l2=error, us=statistics.median(samples), samples_us=samples)


@torch.inference_mode()
def calibrate(model):
    rows = []
    for batch in BATCHES:
        groups = defaultdict(list)
        rng = torch.Generator(device="cuda").manual_seed(30740 + batch)
        for _, p in bases(model):
            n, k = p.step.shape[0], p.step.shape[1] * 64
            key = (batch, n, k, 64)
            for d in (0, 1, 2):
                x = torch.randn(batch, 1, k, dtype=torch.bfloat16, device="cuda", generator=rng)
                y = torch.nn.functional.linear(x.float(), p.effective(d).float()).bfloat16().float()
                groups[key].append((x, p, d, y))
        for key, group in groups.items():
            profile = {"native_first": profile_one(group, "native")}
            for name in layouts(batch):
                if permitted(*key, name):
                    profile[name] = profile_one(group, name)
            profile["native_last"] = profile_one(group, "native")
            winner = choose(profile)
            scratch = (
                0 if winner == "native" else scratch_bytes(batch, key[1], layouts(batch)[winner])
            )
            rows.append(
                dict(
                    key=list(key),
                    count=len(group),
                    profile=profile,
                    selected=winner,
                    scratch_bytes=scratch,
                )
            )
    validate_screen(rows)
    return rows


def distortion(source, calibrated, direct):
    values = []
    for d in range(3):
        target = source.effective(d).float()
        errors = []
        for variant in (calibrated, direct):
            gpu = variant.effective(d)
            ref = materialize(variant.bank[d], variant.step)
            if not torch.equal(gpu, ref):
                raise ValueError("Triton expansion differs from BF16 reference")
            errors.append((target - gpu.float()).square().sum().item())
        power = target.square().sum().item()
        if not math.isfinite(sum(errors) + power) or power <= 0:
            raise ValueError("Nonfinite projection energy")
        values.append([*errors, power])
    if sum(v[0] for v in values) > 1.00001 * sum(v[1] for v in values):
        raise ValueError("Regression against direct absmax")
    return values


@torch.no_grad()
def compile_export(model, *, active, layout=None):
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Evaluation only")
    blocks = [b for b in model.modules() if isinstance(b, LoopDeltaDecoder)]
    if (
        active not in [[x // 4 for x in LAYER_IDS], list(range(8))]
        or [b.layer_idx for b in blocks] != [g * 4 for g in active]
        or any(tuple(b.schedule) != (0, 1, 2) for b in blocks)
        or len(bases(model)) != len(blocks) * 6
        or any(not isinstance(p, LoopLinear) for _, p in bases(model))
    ):
        raise ValueError("Wrong loop parent")
    before = memory(model)
    offsets = offset_digest(model)
    rows = []
    for block in blocks:
        for name, old in list(block.projections.items()):
            new = CompiledProjection(old, fused=True)
            record = dict(layer=block.layer_idx, name=name, coordinates=old.weight.numel())
            if layout is None:
                record["distortion"] = distortion(
                    old, new, CompiledProjection(old, search=False, fused=True)
                )
            rows.append(record)
            block.projections[name] = new
    del old
    gc.collect()
    torch.cuda.synchronize()
    after = memory(model)
    if (
        before - after != SAVED * len(active) // 4
        or sum(r["coordinates"] for r in rows) != COORDINATES * len(active) // 4
    ):
        raise ValueError("Unexpected export storage")
    screen = []
    if layout is None:
        screen = calibrate(model)
        layout = [{"key": e["key"], "selected": e["selected"]} for e in screen]
    plan = verify_layout(layout, {tuple(p.bank.shape[1:]) for _, p in bases(model)})
    for _, p in bases(model):
        n, k = p.bank.shape[1:]
        p.install({b: plan[(b, n, k, 64)] for b in BATCHES})
    digest = tensor_hash(
        (f"{name}.{key}", getattr(p, key)) for name, p in bases(model) for key in ("bank", "step")
    )
    return dict(
        treatment="compiled_int8",
        before=before,
        after=after,
        saved=before - after,
        offsets_sha256=offsets,
        core_sha256=digest,
        rows=rows,
        layout=layout,
        screen=screen,
    )
