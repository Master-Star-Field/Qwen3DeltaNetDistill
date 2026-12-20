"""Progressive full-network recovery from eight independent OCC replacements."""

import json
import random
import hashlib
import argparse
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.events import ROOT, emit


def nmse(prediction, target):
    return (prediction.float() - target.float()).square().sum() / (
        target.float().square().sum().clamp_min(1e-8)
    )


def pair_order(errors, count):
    return sorted(sorted(range(7), key=lambda g: (-errors[g], g))[:count])


def acceptable(before, after, boundaries, tolerance):
    return (
        after["kl"] < before["kl"]
        and after["ce"] <= before["ce"] + tolerance
        and all(after[key] <= before[key] + tolerance for key in boundaries)
    )


def sample_records(records, count, max_tokens, seed):
    candidates = [r for r in records if 1 < len(r["ids"]) <= max_tokens]
    if len(candidates) < count:
        raise ValueError(f"Need {count} complete sequences of at most {max_tokens} tokens")
    return random.Random(seed).sample(candidates, count)


@dataclass
class Chunk:
    ids: torch.Tensor
    targets: torch.Tensor
    inputs: tuple
    outputs: tuple
    boundaries: tuple
    final: torch.Tensor


def geometry(model, ids, offset):
    from occ_distill.models.blocks import masks_and_rope

    ids = ids.to(model.embed_tokens.weight.device)
    lengths = ids.new_full((1,), ids.shape[1] + offset)
    return masks_and_rope(model, ids, lengths, offset)


@torch.no_grad()
def teacher_cache(model, records, width):
    from occ_distill.models.blocks import State, block_forward

    cache = []
    for record in records:
        ids = torch.tensor([record["ids"]])
        state = State()
        chunks = []
        for offset in range(0, ids.shape[1], width):
            tokens = ids[:, offset : offset + width]
            targets = ids[:, offset + 1 : offset + tokens.shape[1] + 1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden, valid, mask, rope = geometry(model, tokens, offset)
                inputs, outputs, boundaries = [], [], []
                for group in range(8):
                    inputs.append(hidden.cpu())
                    for block in model.layers[4 * group : 4 * group + 3]:
                        hidden = block_forward(block, hidden, state, valid, mask, rope)
                    outputs.append(hidden.cpu())
                    hidden = attention(model, group, hidden, state, valid, mask, rope)
                    boundaries.append(hidden.cpu())
                final = model.norm(hidden).cpu()
            state.detach()
            chunks.append(
                Chunk(tokens, targets, tuple(inputs), tuple(outputs), tuple(boundaries), final)
            )
        cache.append(chunks)
    return cache


def attention(teacher, group, hidden, state, valid, mask, rope):
    from occ_distill.models.blocks import block_forward

    return block_forward(teacher.layers[4 * group + 3], hidden, state, valid, mask, rope)


def replacement(groups, group, hidden, state, valid):
    return groups[group][0](hidden, attention_mask=valid, cache=state)


@torch.no_grad()
def prefix_cache(teacher, groups, records, stop):
    from occ_distill.models.blocks import State

    cache = []
    for chunks in records:
        state = State()
        offset = 0
        prefix = []
        for chunk in chunks:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden, valid, mask, rope = geometry(teacher, chunk.ids, offset)
                for group in range(stop):
                    hidden = replacement(groups, group, hidden, state, valid)
                    hidden = attention(teacher, group, hidden, state, valid, mask, rope)
            prefix.append(hidden.cpu())
            state.detach()
            offset += chunk.ids.shape[1]
        cache.append(prefix)
    return cache


def logits_losses(
    student, teacher, embedding, targets, tile, weight, backward, *, temperature=1.0, ce_weight=0.0
):
    """Exact full-vocabulary KL using a bounded number of token positions per tile."""
    count = targets.numel()
    selected = student[0, :count]
    amp = student.is_cuda
    gradient = torch.zeros_like(student) if backward else None
    kl = ce = 0.0
    for start in range(0, count, tile):
        stop = min(start + tile, count)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            ref = F.log_softmax(
                F.linear(teacher[0, start:stop], embedding).float() / temperature, dim=-1
            )
        leaf = selected[start:stop].detach().requires_grad_(backward)
        with (
            torch.set_grad_enabled(backward),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp),
        ):
            logits = F.linear(leaf, embedding).float()
            logp = F.log_softmax(logits / temperature, dim=-1)
            divergence = (ref.exp() * (ref - logp)).sum() * temperature**2
            unscaled = logp if temperature == 1 else F.log_softmax(logits, dim=-1)
            entropy = F.nll_loss(unscaled, targets[0, start:stop], reduction="sum")
        kl += float(divergence.detach())
        ce += float(entropy.detach())
        if backward:
            (derivative,) = torch.autograd.grad((divergence + ce_weight * entropy) * weight, leaf)
            gradient[0, start:stop] = derivative
    return kl, ce, gradient


def local_loss(
    teacher, groups, group, state, clean_state, hidden, chunk, valid, mask, rope, alpha, pair_weight
):
    device = hidden.device
    first = replacement(groups, group, hidden, state, valid)
    target = chunk.outputs[group].to(device)
    intermediate = nmse(first, target)
    if pair_weight is None:
        clean = replacement(groups, group, chunk.inputs[group].to(device), clean_state, valid)
        clean_loss = nmse(clean, target)
        return {
            "total": (1 - alpha) * clean_loss + alpha * intermediate,
            "teacher_input_nmse": clean_loss,
            "student_input_nmse": intermediate,
        }
    middle = attention(teacher, group, first, state, valid, mask, rope)
    terminal = nmse(
        replacement(groups, group + 1, middle, state, valid), chunk.outputs[group + 1].to(device)
    )
    return {
        "total": terminal + pair_weight * intermediate,
        "terminal_nmse": terminal,
        "intermediate_nmse": intermediate,
    }


def sequence(
    teacher, groups, chunks, cfg, *, phase, group=0, prefix=None, alpha=1.0, backward=False
):

    from occ_distill.models.blocks import State

    state, clean_state = State(), State()
    stats = defaultdict(float)
    device = teacher.embed_tokens.weight.device
    total_tokens = sum(c.ids.numel() for c in chunks)
    total_targets = total_tokens - 1
    offset = 0
    for i, chunk in enumerate(chunks):
        width = chunk.ids.numel()
        with torch.set_grad_enabled(backward), torch.autocast("cuda", dtype=torch.bfloat16):
            hidden, valid, mask, rope = geometry(teacher, chunk.ids, offset)
            if phase in {"sequential", "pair"}:
                pieces = local_loss(
                    teacher,
                    groups,
                    group,
                    state,
                    clean_state,
                    prefix[i].to(device),
                    chunk,
                    valid,
                    mask,
                    rope,
                    alpha,
                    None if phase == "sequential" else cfg["pair_weight"],
                )
                if backward:
                    (pieces["total"] * width / total_tokens).backward()
                for key, loss in pieces.items():
                    stats[key] += float(loss.detach()) * width / total_tokens
            else:
                losses = []
                for g in range(8):
                    source = chunk.inputs[g].to(device)
                    if phase == "dev":
                        stats[f"input_nmse_{g}"] += (
                            float(nmse(hidden, source)) * width / total_tokens
                        )
                        clean = replacement(groups, g, source, clean_state, valid)
                        stats[f"clean_nmse_{g}"] += (
                            float(nmse(clean, chunk.outputs[g].to(device))) * width / total_tokens
                        )
                    hidden = replacement(groups, g, hidden, state, valid)
                    error = nmse(hidden, chunk.outputs[g].to(device))
                    stats[f"output_nmse_{g}"] += float(error.detach()) * width / total_tokens
                    losses.append(error)
                    hidden = attention(teacher, g, hidden, state, valid, mask, rope)
                    if phase == "dev":
                        stats[f"boundary_nmse_{g}"] += (
                            float(nmse(hidden, chunk.boundaries[g].to(device)))
                            * width
                            / total_tokens
                        )
                hidden_loss = torch.stack(losses).mean()
                logits_input = teacher.norm(hidden)
                kl, ce, grad = logits_losses(
                    logits_input,
                    chunk.final.to(device),
                    teacher.embed_tokens.weight,
                    chunk.targets.to(device),
                    cfg["logit_tile"],
                    1 / total_targets,
                    backward,
                    temperature=cfg.get("temperature", 1.0),
                    ce_weight=cfg.get("ce_weight", 0.0),
                )
                if backward:
                    hidden_weight = cfg["hidden_weight"] * width / total_tokens
                    torch.autograd.backward(
                        (logits_input, hidden_loss), (grad, hidden_loss.new_tensor(hidden_weight))
                    )
                stats["kl"] += kl / total_targets
                stats["ce"] += ce / total_targets
                stats["hidden_nmse"] += float(hidden_loss.detach()) * width / total_tokens
        state.detach()
        clean_state.detach()
        offset += width
    if "kl" in stats:
        stats["total"] = (
            stats["kl"]
            + cfg["hidden_weight"] * stats["hidden_nmse"]
            + cfg.get("ce_weight", 0.0) * stats["ce"]
        )
    return dict(stats)


def validate(teacher, groups, dev, cfg, step, stage):
    totals = defaultdict(float)
    for chunks in dev:
        for name, result in sequence(teacher, groups, chunks, cfg, phase="dev").items():
            totals[name] += result / len(dev)
    emit("network_dev", step=step, phase=stage, **totals)
    return dict(totals)


def train_unit(teacher, groups, train, dev, cfg, phase, group, step, before):
    active = list(range(8)) if phase == "global" else [group]
    if phase == "pair":
        active.append(group + 1)
    modules = [groups[g] for g in active]
    saved = [{k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in modules]
    parameters = [p for m in modules for p in m.requires_grad_(True).parameters()]
    learning_rate = cfg[f"{phase}_lr"]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, betas=(0.9, 0.95), fused=True)
    prefixes = None if phase == "global" else prefix_cache(teacher, groups, train, group)
    epochs = cfg[f"{phase}_epochs"]
    boundaries = [f"boundary_nmse_{g}" for g in active] if phase != "global" else []
    best = before
    for_epoch_selection = phase == "global"
    for epoch in range(epochs):
        alpha = cfg["alpha"][min(epoch, len(cfg["alpha"]) - 1)]
        for index, chunks in enumerate(train):
            optimizer.zero_grad(set_to_none=True)
            result = sequence(
                teacher,
                groups,
                chunks,
                cfg,
                phase=phase,
                group=group,
                alpha=alpha,
                prefix=None if prefixes is None else prefixes[index],
                backward=True,
            )
            norm = torch.nn.utils.clip_grad_norm_(
                parameters, cfg["gradient_clip"], error_if_nonfinite=True
            )
            lr = learning_rate * min(1.0, (index + epoch * len(train) + 1) / cfg["warmup_steps"])
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            optimizer.step()
            step += 1
            emit(
                "network_train",
                step=step,
                phase=phase,
                group=group,
                learning_rate=lr,
                gradient_norm=float(norm),
                alpha=alpha,
                **result,
            )
        if for_epoch_selection:
            after = validate(teacher, groups, dev, cfg, step, phase)
            if not acceptable(best, after, boundaries, cfg["dev_tolerance"]):
                break
            best = after
            saved = [
                {k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in modules
            ]
    del optimizer
    for module in modules:
        module.zero_grad(set_to_none=True)
        module.requires_grad_(False)
    if not for_epoch_selection:
        after = validate(teacher, groups, dev, cfg, step, phase)
        if acceptable(best, after, boundaries, cfg["dev_tolerance"]):
            best = after
            saved = None
    if saved is not None:
        for module, weights in zip(modules, saved, strict=True):
            module.load_state_dict(weights)
    emit(
        "network_decision",
        step=step,
        phase=phase,
        group=group,
        accepted=best is not before,
        dev_kl_before=before["kl"],
        dev_kl_candidate=after["kl"],
        selected_dev_kl=best["kl"],
    )
    return step, best


def save_stage(root, name, groups, selection, metrics, step):
    folder = root / "checkpoints" / name
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / "training.pt"
    temporary = weights.with_suffix(".tmp")
    torch.save({"groups": {k: v.detach().cpu() for k, v in groups.state_dict().items()}}, temporary)
    temporary.replace(weights)
    atomic_json(folder / "channel-selection.json", selection)
    atomic_json(
        folder / "manifest.json", {"training_sha256": sha256(weights), "step": step, "dev": metrics}
    )
    (folder / "READY").write_text("complete\n", encoding="utf-8")


def measure_wrr(teacher):
    """Time the old serial 16-token schedule and the new parallel schedule on this GPU."""
    import time

    from occ_distill.models.blocks import State
    from occ_distill.models.full_width import FullWidthDecoder

    block = FullWidthDecoder(teacher.layers[0], "wrr").eval()
    weight = teacher.embed_tokens.weight
    tokens = torch.randn(1, 256, weight.shape[1], device=weight.device, dtype=weight.dtype)
    serial = block.multiple_actions
    parallel = block.write_read_read
    rates, reference = {}, None
    for name, width, implementation in (
        ("serial", 16, serial),
        ("parallel", block.training_chunk_tokens, parallel),
    ):
        block.write_read_read = implementation
        for iteration in range(3):
            block.zero_grad(set_to_none=True)
            state = State()
            torch.cuda.synchronize()
            started = time.monotonic()
            outputs = []
            for part in tokens.split(width, dim=1):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hidden = block(part, cache=state)
                hidden.float().square().mean().backward()
                state.detach()
                outputs.append(hidden.detach())
            torch.cuda.synchronize()
            if iteration:
                rates[name] = rates.get(name, 0) + (time.monotonic() - started)
        actual = torch.cat(outputs, dim=1)
        if reference is None:
            reference = actual
        else:
            torch.testing.assert_close(actual.float(), reference.float(), atol=0.10, rtol=0.06)
    emit(
        "wrr_gpu_probe",
        step=0,
        serial_tokens_per_second=512 / rates["serial"],
        parallel_tokens_per_second=512 / rates["parallel"],
        speedup=rates["serial"] / rates["parallel"],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.profile.read_text(encoding="utf-8"))
    from occ_distill.data.prepare import load_records
    from occ_distill.models.blocks import load_teacher
    from occ_distill.models.inference import full_network_groups

    teacher, _ = load_teacher(ROOT)
    if cfg.get("measure_wrr", False):
        measure_wrr(teacher)
    groups, variant = full_network_groups(teacher, args.checkpoint)
    groups.float().eval().requires_grad_(False)
    selection = json.loads((args.checkpoint / "channel-selection.json").read_text())
    manifest = json.loads((args.checkpoint / "manifest.json").read_text())
    digest = sha256(args.checkpoint / "training.pt")
    if manifest["training_sha256"] != digest:
        raise ValueError("Source weights failed SHA256 verification")
    torch.manual_seed(cfg["seed"])
    profile = {"profile": cfg, "source_sha256": digest, "variant": variant}
    caches = {}
    for split, count in (("train", cfg["train_sequences"]), ("validation", cfg["dev_sequences"])):
        records = sample_records(
            load_records(split), count, cfg["max_sequence_tokens"], cfg["seed"]
        )
        profile[f"{split}_sequence_sha256"] = [
            hashlib.sha256(json.dumps(record["ids"]).encode()).hexdigest() for record in records
        ]
        caches[split] = teacher_cache(teacher, records, cfg["chunk_tokens"])
    if set(profile["train_sequence_sha256"]) & set(profile["validation_sequence_sha256"]):
        raise ValueError("Identical sequences found in train and dev")
    atomic_json(ROOT / "runs/network-profile.json", profile)
    train, dev = caches["train"], caches["validation"]
    step = 0
    best = validate(teacher, groups, dev, cfg, step, "assembled")
    save_stage(ROOT, "assembled", groups, selection, best, step)
    if cfg["progressive"]:
        for g in range(8):
            step, best = train_unit(teacher, groups, train, dev, cfg, "sequential", g, step, best)
        save_stage(ROOT, "sequential", groups, selection, best, step)
        drift = [best[f"boundary_nmse_{g}"] + best[f"output_nmse_{g + 1}"] for g in range(7)]
        for g in pair_order(drift, cfg["pair_count"]):
            step, best = train_unit(teacher, groups, train, dev, cfg, "pair", g, step, best)
        save_stage(ROOT, "pairwise", groups, selection, best, step)
    step, best = train_unit(teacher, groups, train, dev, cfg, "global", 0, step, best)
    save_stage(ROOT, "global", groups, selection, best, step)
    emit("network_complete", step=step, **best)


if __name__ == "__main__":
    main()
