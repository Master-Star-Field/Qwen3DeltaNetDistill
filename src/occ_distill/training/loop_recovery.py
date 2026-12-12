"""Train a single shared GDN + FFN cell for each selected three-layer region of OCC."""

import gc
import json
import math
import time
import random
import shutil
import argparse
from types import SimpleNamespace
from pathlib import Path
from collections import defaultdict

import torch

from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.paths import ROOT, CONFIG_ROOT, PACKAGE_ROOT
from occ_distill.runtime.events import emit
from occ_distill.training.network import (
    StreamingTeacher,
    sequence,
    validate,
    teacher_cache,
)
from occ_distill.models.loop_delta import (
    ARCHITECTURE,
    DEFAULT_SCHEDULE,
    LoopLinear,
    make_groups,
    reference_expand,
)
from occ_distill.data.holdout_guard import digest, verify_inputs
from occ_distill.training.recovery_resume import load_resume, save_resume


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_space(required_gib):
    free = shutil.disk_usage(ROOT).free
    if free < required_gib * 2**30:
        raise RuntimeError(f"Only {free / 2**30:.2f} GiB free, need {required_gib} for this write")
    return free / 2**30


def source_identity(model, cfg):
    if model.name != cfg["teacher_revision"]:
        raise ValueError("Unexpected OCC revision")
    if sha256(model / "config.json") != cfg["teacher_config_sha256"]:
        raise ValueError("Unexpected teacher configuration")
    index = model / "model.safetensors.index.json"
    if sha256(index) != cfg["teacher_index_sha256"]:
        raise ValueError("Unexpected source checkpoint index")
    files = sorted(set(read(index)["weight_map"].values()))
    if {p.name for p in model.glob("model-*.safetensors")} != set(files):
        raise ValueError("The teacher shard set is incomplete or ambiguous")
    hashes = {name: sha256(model / name) for name in files}
    # Xet's final cache object name can differ from the actual file's LFS SHA256.
    if hashes != cfg["teacher_shards"]:
        raise ValueError("Teacher weights differ from the pinned Hub revision")
    return hashes


def check_profile(cfg, manifest):
    active = cfg["active_groups"]
    if (
        len(active) < 4
        or active != sorted(set(active))
        or any(type(g) is not int or g not in range(8) for g in active)
    ):
        raise ValueError("Need at least four distinct full-width loop groups")
    if manifest["gsm8k_rows"] != 0:
        raise ValueError("This protocol excludes the entire GSM8K source")
    for split in ("train", "validation"):
        spec = manifest["splits"][split]
        if (spec["records"], spec["tokens"]) != tuple(cfg["budget"][split]):
            raise ValueError(f"Mismatched {split} budget")
    points = cfg["validate_steps"]
    if (
        not points
        or points != sorted(set(points))
        or points[0] <= 0
        or points[-1] != cfg["budget"]["train"][0]
    ):
        raise ValueError("Select only trained candidates, including the final step")
    if cfg["ce_weight"] or not cfg["analytic_logit_gradient"]:
        raise ValueError("This run distills a frozen teacher using exact KL + hidden NMSE")
    if not 0 < cfg["warmup_steps"] < points[-1] or cfg["global_gradient_chunks"] < 1:
        raise ValueError("Invalid training schedule")


def verify_evaluation_files(cfg):
    for name, expected in cfg["evaluation_files"].items():
        path = (
            CONFIG_ROOT / name.removeprefix("config/")
            if name.startswith("config/")
            else ROOT / name
        )
        if sha256(path) != expected:
            raise ValueError(f"Unexpected benchmark asset {name}")


def learning_rate(cfg, step):
    total = cfg["budget"]["train"][0]
    warm = cfg["warmup_steps"]
    if step <= warm:
        return cfg["learning_rate"] * step / warm
    progress = (step - warm) / (total - warm)
    return cfg["learning_rate"] * (0.1 + 0.9 * math.cos(0.5 * math.pi * progress) ** 2)


def select_trained(candidates, initial, ce_tolerance):
    if not candidates or any(s <= 0 for s in candidates):
        raise ValueError("An untrained or missing model cannot be used for final scoring")
    if any(
        not math.isfinite(row[key])
        for row in [initial, *candidates.values()]
        for key in ("kl", "ce", "hidden_nmse")
    ):
        raise ValueError("Non-finite selection evidence")
    eligible = [s for s, d in candidates.items() if d["ce"] <= initial["ce"] + ce_tolerance]

    def key(s):
        return candidates[s]["kl"], candidates[s]["hidden_nmse"], s

    return min(eligible or candidates, key=key), bool(eligible)


def depth_safe(base, reduced, cfg):
    return all(
        math.isfinite(reduced[key]) and reduced[key] <= base[key] + tolerance
        for key, tolerance in cfg["depth_tolerance"].items()
    )


@torch.no_grad()
def verify_packing(groups):
    """Check all compressed matrices on the worker, including the actual Triton path."""
    hard_tied = entries = 0
    projections = [m for m in groups.modules() if isinstance(m, LoopLinear)]
    if not projections:
        raise RuntimeError("No loop matrices")
    for module in projections:
        if module.forward_dtype != torch.bfloat16 or module.weight.dtype != torch.float32:
            raise RuntimeError("Expected FP32 master weights and BF16 projections")
        for d in (1, 2):
            expected = reference_expand(
                module.weight.bfloat16(),
                module.codes[d - 1],
                module.scales[d - 1],
                module.group_size,
            )
            if not torch.equal(expected, module.effective(d)) or not torch.isfinite(expected).all():
                raise RuntimeError("Expanded loop projection differs from reference")
        hard_tied += int(module.codes.eq(0).all(0).sum())
        entries += module.weight.numel()
    packed_bytes = sum(
        x.numel() * (2 if x.is_floating_point() else x.element_size())
        for x in groups.state_dict().values()
    )
    return {
        "trainable": sum(p.numel() for p in groups.parameters() if p.requires_grad),
        "packed_student_bytes": packed_bytes,
        "shared_projection_matrices": len(projections),
        "coordinates_without_offsets": hard_tied / entries,
    }


@torch.no_grad()
def check_incremental(groups, teacher, train_row, cfg):
    """Test the worker's actual FLA scans and single-token caches before optimization."""
    from occ_distill.models.blocks import State

    input_ids = torch.tensor([train_row["ids"][:32]], device="cuda")
    hidden = teacher.embed_tokens(input_ids)
    valid = torch.ones_like(input_ids, dtype=torch.bool)
    errors = {}
    for g in cfg["active_groups"]:
        cell = groups[g][0]
        reference = cell(hidden, attention_mask=valid, cache=State())
        static = SimpleNamespace(decode=False)
        static.recurrent, static.conv = cell.allocate_state(1, hidden.device, hidden.dtype)
        prefix = cell(hidden[:, :-4], attention_mask=valid[:, :-4], cache=static)
        static.decode = True
        decoded = [
            cell(hidden[:, i : i + 1], attention_mask=valid[:, i : i + 1], cache=static)
            for i in range(hidden.shape[1] - 4, hidden.shape[1])
        ]
        y = torch.cat([prefix, *decoded], dim=1)
        diff = (reference[:, -4:].float() - y[:, -4:].float()).square().mean()
        nmse = float(diff / reference[:, -4:].float().square().mean().clamp_min(1e-8))
        if not math.isfinite(nmse) or nmse > 0.02:
            raise RuntimeError(f"Incremental GDN mismatch in group {g}: {nmse}")
        errors[f"decode_nmse_{g}"] = nmse
    emit("loop_incremental", step=0, **errors)


class FFNControl:
    """A validation-only intervention leaving every teacher DeltaNet update untouched."""

    def __init__(self, blocks, mode):
        self.blocks = blocks
        self.mode = mode

    def __call__(self, hidden, position_embeddings, attention_mask, cache):
        del position_embeddings
        for depth, block in enumerate(self.blocks):
            hidden = hidden + block.linear_attn(
                block.input_layernorm(hidden), cache=cache, attention_mask=attention_mask
            )
            if self.mode == "shared_three":
                hidden = hidden + self.blocks[0].mlp(block.post_attention_layernorm(hidden))
            elif self.mode == "native_three":
                hidden = hidden + block.mlp(block.post_attention_layernorm(hidden))
            elif self.mode == "single_end" and depth == 2:
                first = self.blocks[0]
                hidden = hidden + first.mlp(first.post_attention_layernorm(hidden))
        return hidden


@torch.no_grad()
def probe(teacher, groups, chunks, cfg):
    sums = defaultdict(float)
    for episode in chunks:
        row = sequence(teacher, groups, episode, cfg, phase="global")
        for key in ("ce", "kl", "hidden_nmse"):
            sums[key] += row[key] / len(chunks)
    return dict(sums)


def probe_records(dev):
    rows = []
    available = {r["recovery_domain"] for r in dev}
    # Preserve the original four probes for v1. The disjoint v2 split contains
    # only replay_3, plus a separate ordering domain and long keyed ledgers.
    lookup = "retrieval" if "retrieval" in available else "key_lookup"
    third = "replay_0" if "replay_0" in available else "ordering"
    domains = ("replay_3", "math", third, lookup)
    if not available.issuperset(domains):
        raise ValueError("Missing validation domains for the depth probes")
    for domain in domains:
        options = [r for r in dev if r["recovery_domain"] == domain]
        rows.append(min(options, key=lambda x: (len(x["ids"]), x["record_id"])))
    return rows


def ffn_ablation(teacher, dev, cfg):
    episodes = teacher_cache(teacher, probe_records(dev), cfg["chunk_tokens"], global_only=True)
    evidence = {}
    for mode in ("native_three", "single_end", "shared_three"):
        groups = [
            [FFNControl(teacher.layers[4 * g : 4 * g + 3], mode)]
            if g in cfg["active_groups"]
            else []
            for g in range(8)
        ]
        metrics = probe(teacher, groups, episodes, cfg)
        evidence[mode] = metrics
        emit(f"loop_ffn/{mode}", step=0, **metrics)
    if evidence["native_three"]["kl"] > 1e-4:
        raise RuntimeError("FFN control is not equivalent to the frozen teacher")
    atomic_json(ROOT / "runs/loop-ffn-ablation.json", evidence)


def screen_depth(teacher, groups, dev, cfg, step, reference):
    """Reduce only whole iterations, so future tokens never observe a stale state."""
    episodes = teacher_cache(
        teacher, probe_records(dev.records), cfg["chunk_tokens"], global_only=True
    )
    base = probe(teacher, groups, episodes, cfg)
    evidence = {"default": base, "candidates": {}}
    for g in cfg["active_groups"]:
        cell = groups[g][0]
        cell.set_schedule((0, 2))
        reduced = probe(teacher, groups, episodes, cfg)
        cell.set_schedule(DEFAULT_SCHEDULE)
        keep = depth_safe(base, reduced, cfg)
        evidence["candidates"][str(g)] = {**reduced, "screen_pass": keep}
        emit("loop_depth", step=step, group=g, **reduced, screen_pass=keep)
    accepted = {g for g, row in evidence["candidates"].items() if row["screen_pass"]}
    if accepted:
        for g in accepted:
            groups[int(g)][0].set_schedule((0, 2))
        combined = validate(teacher, groups, dev, cfg, step, "reduced_depth")
        evidence["combined_dev"] = combined
        if not depth_safe(reference, combined, cfg):
            for g in accepted:
                groups[int(g)][0].set_schedule(DEFAULT_SCHEDULE)
    schedules = {str(g): list(groups[g][0].schedule) for g in cfg["active_groups"]}
    evidence["selected"] = schedules
    atomic_json(ROOT / "runs/loop-depth.json", evidence)
    return schedules


def export_candidate(groups, selection, metrics, identity, step):
    check_space(4)
    path = ROOT / "checkpoints" / f"candidate-{step}"
    path.mkdir()
    target = path / "training.pt"
    portable = {}
    for name, value in groups.state_dict().items():
        dtype = torch.bfloat16 if value.is_floating_point() else value.dtype
        portable[name] = value.detach().to(device="cpu", dtype=dtype)
    torch.save({"groups": portable}, target)
    atomic_json(path / "channel-selection.json", selection)
    atomic_json(
        path / "manifest.json",
        {"training_sha256": sha256(target), "identity": identity, "step": step, "dev": metrics},
    )
    (path / "READY").write_text("complete\n", encoding="utf-8")
    return path


def candidate_metadata(path, identity):
    data = read(path / "manifest.json")
    if (
        not (path / "READY").is_file()
        or data["identity"] != identity
        or data["training_sha256"] != sha256(path / "training.pt")
    ):
        raise ValueError("Incomplete or corrupt trained student")
    return data


def train(teacher, groups, train_data, dev, cfg, selection, identity, resume):
    parameters = [p for p in groups.parameters() if p.requires_grad]
    if any(p.requires_grad for p in teacher.parameters()):
        raise RuntimeError("Teacher must be frozen")
    if any(
        p.requires_grad for blocks in groups for cell in blocks for p in cell.gates.parameters()
    ):
        raise RuntimeError("Depth controls must remain frozen")
    mix = [cell.input_mix for blocks in groups for cell in blocks]
    matrices = [p for p in parameters if p.ndim == 2]
    if len(matrices) != len(mix) * 6 or len(parameters) != len(mix) + len(matrices):
        raise ValueError("Unexpected depth-specific trainable parameters")
    optimizer = torch.optim.AdamW(
        [{"params": matrices}, {"params": mix}],
        lr=cfg["learning_rate"],
        betas=(0.9, 0.95),
        weight_decay=0.0,
        fused=True,
    )
    start = 0
    candidates = {}
    if resume:
        payload = load_resume(resume, identity)
        start = payload["step"]
        if not 0 < start <= len(train_data):
            raise ValueError("Invalid resume step")
        groups.load_state_dict(payload["groups"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        del payload
        for step in cfg["validate_steps"]:
            if step <= start:
                old_path = resume.parent.parent / "checkpoints" / f"candidate-{step}"
                metrics = candidate_metadata(old_path, identity)["dev"]
                target = ROOT / "checkpoints" / old_path.name
                shutil.copytree(old_path, target)
                candidates[step] = metrics
        emit("network_resume", step=start)
    total_tokens = sum(len(row["ids"]) for row in train_data.records[:start])
    for step, chunks in enumerate(train_data.iter_from(start), start + 1):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        metrics = sequence(teacher, groups, chunks, cfg, phase="global", backward=True)
        if not all(math.isfinite(x) for x in metrics.values()):
            raise RuntimeError("Non-finite distillation objective")
        norm = torch.nn.utils.clip_grad_norm_(
            parameters, cfg["gradient_clip"], error_if_nonfinite=True
        )
        if step == 1 and any(p.grad is None or not p.grad.abs().max().item() for p in matrices):
            raise RuntimeError("A shared projection did not receive a distillation gradient")
        rate = learning_rate(cfg, step)
        optimizer.param_groups[0]["lr"] = rate
        optimizer.param_groups[1]["lr"] = rate * cfg["mix_lr_multiplier"]
        optimizer.step()
        count = sum(chunk.ids.numel() for chunk in chunks)
        total_tokens += count
        mix_max = float(torch.stack([x.detach().abs().max() for x in mix]).max())
        emit(
            "network_train",
            step=step,
            phase="loop",
            learning_rate=rate,
            gradient_norm=float(norm),
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            mix_max=mix_max,
            tokens_seen=total_tokens,
            student_tokens_per_second=count / (time.monotonic() - started),
            **metrics,
        )
        if step in cfg["validate_steps"]:
            current = validate(teacher, groups, dev, cfg, step, "trained")
            candidates[step] = current
            export_candidate(groups, selection, current, identity, step)
        if step % cfg["recovery_checkpoint_every"] == 0 or step == len(train_data):
            free = check_space(16 if len(cfg["active_groups"]) > 4 else 10)
            save_resume(ROOT / "recovery", groups, optimizer, step, identity)
            emit("network_recovery_saved", step=step, free_before_gib=free)
    if total_tokens != cfg["budget"]["train"][1]:
        raise RuntimeError("Token budget mismatch")
    optimizer.zero_grad(set_to_none=True)
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    cfg = read(args.profile)
    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    manifest = verify_inputs(
        ROOT / "data", ROOT / "data/evaluation", model / "tokenizer.json", cfg["manifest_sha256"]
    )
    check_profile(cfg, manifest)
    verify_evaluation_files(cfg)
    check_space(cfg["minimum_free_gib"])
    torch.manual_seed(cfg["seed"])
    from occ_distill.data.prepare import load_records
    from occ_distill.models.blocks import load_teacher

    source = source_identity(model, cfg)
    profile = {
        "profile": cfg,
        "source": source,
        "corpus": manifest,
        "code": {
            name: sha256(PACKAGE_ROOT / name)
            for name in (
                "models/blocks.py",
                "models/loop_delta.py",
                "models/loop_delta_kernel.py",
                "training/network.py",
                "training/loop_recovery.py",
                "data/holdout_guard.py",
            )
        },
    }
    if "balanced_validation" in cfg:
        profile["code"]["training/balanced_dev.py"] = sha256(
            PACKAGE_ROOT / "training/balanced_dev.py"
        )
    identity = digest(profile)
    atomic_json(ROOT / "runs/loop-profile.json", {**profile, "identity": identity})
    selection = {
        "architecture": ARCHITECTURE,
        "variant": "loop_delta",
        "active_groups": cfg["active_groups"],
        "group_size": cfg["group_size"],
        "hard_shared": cfg["hard_shared"],
    }
    teacher, _ = load_teacher(ROOT)
    groups = make_groups(teacher, selection, initialize=True).eval()
    packing = verify_packing(groups)
    original_bytes = sum(
        p.numel() * p.element_size()
        for g in cfg["active_groups"]
        for b in teacher.layers[g * 4 : g * 4 + 3]
        for p in b.parameters()
    )
    emit("loop_storage", step=0, replaced_teacher_bytes=original_bytes, **packing)
    if packing["packed_student_bytes"] >= original_bytes:
        raise ValueError("Student storage exceeds the replaced modules")
    rows = load_records("train")
    random.Random(cfg["seed"]).shuffle(rows)
    check_incremental(groups, teacher, rows[0], cfg)
    validation_rows = load_records("validation")
    train_data = StreamingTeacher(teacher, rows, cfg["chunk_tokens"], global_only=True)
    dev = StreamingTeacher(teacher, validation_rows, cfg["chunk_tokens"])
    if cfg["ffn_control"]:
        ffn_ablation(teacher, dev.records, cfg)
    initial = validate(teacher, groups, dev, cfg, 0, "initialized")
    candidates = train(teacher, groups, train_data, dev, cfg, selection, identity, args.resume)
    gc.collect()
    torch.cuda.empty_cache()
    balance = None
    if "balanced_validation" in cfg:
        from occ_distill.training.balanced_dev import select_balanced

        step, balance = select_balanced(candidates, initial, cfg)
        ce_ok = balance[step]["ce_gate"]
        emit("loop_selection", step=len(train_data), selected_step=step, **balance[step])
    else:
        step, ce_ok = select_trained(candidates, initial, cfg["dev_ce_tolerance"])
    path = ROOT / "checkpoints" / f"candidate-{step}"
    info = candidate_metadata(path, identity)
    saved = torch.load(path / "training.pt", map_location="cpu", mmap=True, weights_only=True)
    groups.load_state_dict(saved["groups"], strict=True)
    del saved
    schedules = screen_depth(teacher, groups, dev, cfg, step, candidates[step])
    selection["schedules"] = schedules
    atomic_json(path / "channel-selection.json", selection)
    decision = {
        "checkpoint": path.name,
        "training_sha256": info["training_sha256"],
        "selection_sha256": sha256(path / "channel-selection.json"),
        "selected_step": step,
        "ce_gate": ce_ok,
        "initial": initial,
        "candidates": candidates,
        "schedules": schedules,
    }
    if balance is not None:
        decision["domain_selection"] = balance
    atomic_json(ROOT / "runs/loop-decision.json", decision)
    emit(
        "network_complete",
        step=len(train_data),
        selected_step=step,
        selected_dev_kl=candidates[step]["kl"],
        selected_dev_ce=candidates[step]["ce"],
        passes=sum(map(len, schedules.values())),
        ce_gate=ce_ok,
    )


if __name__ == "__main__":
    main()
