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
    assistant_targets: torch.Tensor


def geometry(model, ids, offset):
    from occ_distill.models.blocks import masks_and_rope

    ids = ids.to(model.embed_tokens.weight.device)
    lengths = ids.new_full((1,), ids.shape[1] + offset)
    return masks_and_rope(model, ids, lengths, offset)


@torch.no_grad()
def teacher_cache(model, records, width, *, global_only=False):
    from occ_distill.models.blocks import State, block_forward

    cache = []
    for record in records:
        ids = torch.tensor([record["ids"]])
        assistant = torch.tensor([record["assistant"]], dtype=torch.bool)
        state = State()
        chunks = []
        for offset in range(0, ids.shape[1], width):
            tokens = ids[:, offset : offset + width]
            targets = ids[:, offset + 1 : offset + tokens.shape[1] + 1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden, valid, mask, rope = geometry(model, tokens, offset)
                inputs, outputs, boundaries = [], [], []
                for group in range(8):
                    if not global_only:
                        inputs.append(hidden.cpu())
                    for block in model.layers[4 * group : 4 * group + 3]:
                        hidden = block_forward(block, hidden, state, valid, mask, rope)
                    outputs.append(hidden.cpu())
                    hidden = attention(model, group, hidden, state, valid, mask, rope)
                    if not global_only:
                        boundaries.append(hidden.cpu())
                final = model.norm(hidden).cpu()
            state.detach()
            chunks.append(
                Chunk(
                    tokens,
                    targets,
                    tuple(inputs),
                    tuple(outputs),
                    tuple(boundaries),
                    final,
                    assistant[:, offset + 1 : offset + tokens.shape[1] + 1],
                )
            )
        cache.append(chunks)
    return cache


class StreamingTeacher:
    """Retain a single complete episode's teacher activations in host memory."""

    def __init__(self, teacher, records, width, *, global_only=False):
        self.teacher = teacher
        self.records = records
        self.width = width
        self.global_only = global_only

    def __len__(self):
        return len(self.records)

    def __iter__(self):
        return self.iter_from(0)

    def iter_from(self, start):
        for record in self.records[start:]:
            yield teacher_cache(self.teacher, [record], self.width, global_only=self.global_only)[0]


def attention(teacher, group, hidden, state, valid, mask, rope):
    from occ_distill.models.blocks import block_forward

    return block_forward(teacher.layers[4 * group + 3], hidden, state, valid, mask, rope)


def replacement(teacher, groups, group, hidden, state, valid):
    blocks = groups[group] or teacher.layers[4 * group : 4 * group + 3]
    for block in blocks:
        hidden = block(hidden, position_embeddings=None, attention_mask=valid, cache=state)
    return hidden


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
                    hidden = replacement(teacher, groups, group, hidden, state, valid)
                    hidden = attention(teacher, group, hidden, state, valid, mask, rope)
            prefix.append(hidden.cpu())
            state.detach()
            offset += chunk.ids.shape[1]
        cache.append(prefix)
    return cache


def logits_losses(
    student,
    teacher,
    embedding,
    targets,
    tile,
    weight,
    backward,
    *,
    temperature=1.0,
    ce_weight=0.0,
    token_weights=None,
    ce_token_weights=None,
    analytic_gradient=False,
):
    """Exact full-vocabulary KL using a bounded number of token positions per tile."""
    count = targets.numel()
    selected = student[0, :count]
    amp = student.is_cuda
    gradient = torch.zeros_like(student) if backward else None
    kl = ce = weighted_ce = 0.0
    for start in range(0, count, tile):
        stop = min(start + tile, count)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            ref = F.log_softmax(
                F.linear(teacher[0, start:stop], embedding).float() / temperature, dim=-1
            )
        leaf = selected[start:stop].detach().requires_grad_(backward and not analytic_gradient)
        with (
            torch.set_grad_enabled(backward and not analytic_gradient),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp),
        ):
            projection = F.linear(leaf, embedding)
            logits = projection.float()
            logp = F.log_softmax(logits / temperature, dim=-1)
            factor = 1.0 if token_weights is None else token_weights[0, start:stop]
            ref_probability = ref.exp()
            divergence = ((ref_probability * (ref - logp)).sum(-1) * factor).sum() * temperature**2
            unscaled = logp if temperature == 1 else F.log_softmax(logits, dim=-1)
            labels = targets[0, start:stop]
            ignore_index = -100
            nll = F.nll_loss(unscaled, labels, ignore_index=ignore_index, reduction="none")
            entropy = (nll * factor).sum()
            ce_factor = factor if ce_token_weights is None else ce_token_weights[0, start:stop]
            objective_ce = entropy if ce_token_weights is None else (nll * ce_factor).sum()
            if backward and analytic_gradient:
                # The output head is frozen. Project the logit derivative back to the hidden
                # states without building a vocabulary-sized autograd graph for each tile.
                kl_scale = torch.as_tensor(factor, device=logp.device).unsqueeze(-1) * temperature
                logit_gradient = logp.exp_()
                if ce_weight:
                    valid_labels = labels != ignore_index
                    ce_scale = (valid_labels * ce_factor * ce_weight).unsqueeze(-1)
                    if temperature == 1:
                        logit_gradient.mul_(kl_scale + ce_scale)
                    else:
                        logit_gradient.mul_(kl_scale).addcmul_(unscaled.exp_(), ce_scale)
                    label_column = labels.masked_fill(~valid_labels, 0).unsqueeze(-1)
                    logit_gradient.scatter_(
                        -1, label_column, logit_gradient.gather(-1, label_column) - ce_scale
                    )
                else:
                    logit_gradient.mul_(kl_scale)
                logit_gradient.addcmul_(ref_probability, -kl_scale).mul_(weight)
                gradient[0, start:stop] = logit_gradient.to(projection.dtype) @ embedding
        kl += float(divergence.detach())
        ce += float(entropy.detach())
        weighted_ce += float(objective_ce.detach())
        if backward and not analytic_gradient:
            (derivative,) = torch.autograd.grad(
                (divergence + ce_weight * objective_ce) * weight, leaf
            )
            gradient[0, start:stop] = derivative
    return kl, ce, weighted_ce, gradient


def local_loss(
    teacher, groups, group, state, clean_state, hidden, chunk, valid, mask, rope, alpha, pair_weight
):
    device = hidden.device
    first = replacement(teacher, groups, group, hidden, state, valid)
    target = chunk.outputs[group].to(device)
    intermediate = nmse(first, target)
    if pair_weight is None:
        clean = replacement(
            teacher, groups, group, chunk.inputs[group].to(device), clean_state, valid
        )
        clean_loss = nmse(clean, target)
        return {
            "total": (1 - alpha) * clean_loss + alpha * intermediate,
            "teacher_input_nmse": clean_loss,
            "student_input_nmse": intermediate,
        }
    middle = attention(teacher, group, first, state, valid, mask, rope)
    terminal = nmse(
        replacement(teacher, groups, group + 1, middle, state, valid),
        chunk.outputs[group + 1].to(device),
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
    answer_boost = (
        cfg.get("assistant_token_weight", 1.0) - 1 if backward and phase == "global" else 0
    )
    assistant_count = sum(int(chunk.assistant_targets.sum()) for chunk in chunks)
    target_weight = total_targets + answer_boost * assistant_count
    assistant_ce = phase in {"global", "dev"} and cfg.get("assistant_ce_only", False)
    ce_scale = target_weight / max(1, assistant_count)
    span = cfg.get("global_gradient_chunks", 1) if backward and phase == "global" else 1
    outputs, gradients = [], []
    offset = 0
    for i, chunk in enumerate(chunks):
        boundary = (i + 1) % span == 0 or i + 1 == len(chunks)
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
                    if phase == "dev":
                        source = chunk.inputs[g].to(device)
                        stats[f"input_nmse_{g}"] += (
                            float(nmse(hidden, source)) * width / total_tokens
                        )
                        clean = replacement(teacher, groups, g, source, clean_state, valid)
                        stats[f"clean_nmse_{g}"] += (
                            float(nmse(clean, chunk.outputs[g].to(device))) * width / total_tokens
                        )
                    hidden = replacement(teacher, groups, g, hidden, state, valid)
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
                kl, ce, objective_ce, grad = logits_losses(
                    logits_input,
                    chunk.final.to(device),
                    teacher.embed_tokens.weight,
                    chunk.targets.to(device),
                    cfg["logit_tile"],
                    1 / target_weight,
                    backward,
                    temperature=cfg.get("temperature", 1.0),
                    analytic_gradient=cfg.get("analytic_logit_gradient", False),
                    ce_weight=cfg.get("ce_weight", 0.0),
                    ce_token_weights=(
                        chunk.assistant_targets.to(device) * ce_scale if assistant_ce else None
                    ),
                    token_weights=(
                        1 + answer_boost * chunk.assistant_targets.to(device)
                        if answer_boost
                        else None
                    ),
                )
                if backward:
                    hidden_weight = cfg["hidden_weight"] * width / total_tokens
                    outputs.extend((logits_input, hidden_loss))
                    gradients.extend((grad, hidden_loss.new_tensor(hidden_weight)))
                    if boundary:
                        torch.autograd.backward(outputs, gradients)
                        outputs.clear()
                        gradients.clear()
                stats["kl"] += kl / target_weight
                stats["ce"] += ce / target_weight
                if assistant_ce and assistant_count:
                    stats["assistant_ce"] += objective_ce / target_weight
                stats["hidden_nmse"] += float(hidden_loss.detach()) * width / total_tokens
        if boundary:
            state.detach()
            clean_state.detach()
        offset += width
    if "kl" in stats:
        stats["total"] = (
            stats["kl"]
            + cfg["hidden_weight"] * stats["hidden_nmse"]
            + cfg.get("ce_weight", 0.0)
            * (stats.get("assistant_ce", 0.0) if assistant_ce else stats["ce"])
        )
    return dict(stats)


def validate(teacher, groups, dev, cfg, step, stage):
    totals = defaultdict(float)
    counts = defaultdict(int)
    if "balanced_validation" in cfg:
        from occ_distill.training import balanced_dev

        balanced_dev.check_validation(cfg, dev.records)
    for index, chunks in enumerate(dev):
        metrics = sequence(teacher, groups, chunks, cfg, phase="dev")
        for name, result in metrics.items():
            totals[name] += result
            counts[name] += 1
        record = dev.records[index] if isinstance(dev, StreamingTeacher) else {}
        if "balanced_validation" in cfg:
            balanced_dev.add_metrics(totals, counts, record, metrics)
        domain = record.get("recovery_domain")
        if domain and "assistant_ce" in metrics:
            name = f"assistant_ce_{domain}"
            totals[name] += metrics["assistant_ce"]
            counts[name] += 1
    totals = {name: total / counts[name] for name, total in totals.items()}
    if "balanced_validation" in cfg:
        balanced_dev.summarize_domains(totals, counts, cfg["balanced_validation"])
    emit("network_dev", step=step, phase=stage, **totals)
    return dict(totals)


def train_unit(
    teacher,
    groups,
    train,
    dev,
    cfg,
    phase,
    group,
    step,
    before,
    *,
    on_candidate=None,
    recovery_identity=None,
    resume_pointer=None,
):
    active = [g for g, blocks in enumerate(groups) if blocks] if phase == "global" else [group]
    if phase == "pair":
        active.append(group + 1)
    modules = [groups[g] for g in active]
    saved = [{k: v.detach().cpu().clone() for k, v in m.state_dict().items()} for m in modules]
    parameters = [p for m in modules for p in m.requires_grad_(True).parameters()]
    learning_rate = cfg[f"{phase}_lr"]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, betas=(0.9, 0.95), fused=True)
    streamed = isinstance(train, StreamingTeacher)
    prefixes = None
    if phase != "global" and not streamed:
        prefixes = prefix_cache(teacher, groups, train, group)
    epochs = cfg[f"{phase}_epochs"]
    boundaries = [f"boundary_nmse_{g}" for g in active] if phase != "global" else []
    best = before
    for_epoch_selection = phase == "global"
    resume_interval = cfg.get("recovery_checkpoint_every", 0) if recovery_identity else 0
    start_index = 0
    measure_memory = cfg.get("measure_step_memory", False)
    if resume_pointer is not None:
        from occ_distill.training.recovery_resume import load_resume

        payload = load_resume(resume_pointer, recovery_identity)
        start_index = payload["step"]
        if not 0 < start_index <= len(train):
            raise ValueError("Resume step lies outside the training epoch")
        groups.load_state_dict(payload["groups"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        del payload
        step = start_index
        emit("network_resume", step=step, phase=phase)
    for epoch in range(epochs):
        alpha = cfg["alpha"][min(epoch, len(cfg["alpha"]) - 1)]
        records = train.iter_from(start_index) if streamed else iter(train[start_index:])
        for index, chunks in enumerate(records, start=start_index):
            optimizer.zero_grad(set_to_none=True)
            if measure_memory:
                torch.cuda.reset_peak_memory_stats()
            prefix = None if prefixes is None else prefixes[index]
            if streamed and phase != "global":
                prefix = prefix_cache(teacher, groups, [chunks], group)[0]
            result = sequence(
                teacher,
                groups,
                chunks,
                cfg,
                phase=phase,
                group=group,
                alpha=alpha,
                prefix=prefix,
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
            if measure_memory:
                result["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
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
            if resume_interval and (step % resume_interval == 0 or index + 1 == len(train)):
                from occ_distill.training.recovery_resume import save_resume

                save_resume(ROOT / "recovery", groups, optimizer, step, recovery_identity)
                emit("network_recovery_saved", step=step, phase=phase)
        if for_epoch_selection:
            after = validate(teacher, groups, dev, cfg, step, phase)
            if on_candidate is not None:
                on_candidate(step, after)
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
        dev_ce_before=before["ce"],
        dev_ce_candidate=after["ce"],
        selected_dev_ce=best["ce"],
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
    parser.add_argument("--resume-sequential", action="store_true")
    parser.add_argument("--resume-global", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.profile.read_text(encoding="utf-8"))
    interval = cfg.get("recovery_checkpoint_every", 0)
    if type(interval) is not int or interval < 0:
        raise ValueError("recovery_checkpoint_every must be a nonnegative integer")
    if interval or args.resume_global is not None:
        if cfg["progressive"] or cfg["global_epochs"] != 1 or args.resume_sequential:
            raise ValueError("Rolling checkpoint recovery requires a single global epoch")
    gradient_chunks = cfg.get("global_gradient_chunks", 1)
    if type(gradient_chunks) is not int or gradient_chunks < 1:
        raise ValueError("global_gradient_chunks must be a positive integer")
    from occ_distill.data.prepare import load_records
    from occ_distill.models.blocks import load_teacher
    from occ_distill.models.inference import full_network_groups

    manifest = json.loads((args.checkpoint / "manifest.json").read_text())
    digest = sha256(args.checkpoint / "training.pt")
    if manifest["training_sha256"] != digest:
        raise ValueError("Source weights failed SHA256 verification")
    if args.resume_sequential:
        if not cfg["progressive"] or args.checkpoint != ROOT / "checkpoints" / "sequential":
            raise ValueError("Resume requires the sequential checkpoint in the new run directory")
        if not (args.checkpoint / "READY").is_file():
            raise ValueError("Sequential checkpoint is incomplete")
        old_profile = json.loads((ROOT / "runs" / "parent-network-profile.json").read_text())
        if cfg != old_profile["profile"]:
            raise ValueError("Resume profile differs from the original profile")
    teacher, _ = load_teacher(ROOT)
    if cfg.get("measure_wrr", False):
        measure_wrr(teacher)
    groups, variant = full_network_groups(teacher, args.checkpoint)
    groups.float().eval().requires_grad_(False)
    selection = json.loads((args.checkpoint / "channel-selection.json").read_text())
    active = cfg.get("active_groups", selection.get("active_groups", list(range(8))))
    if (
        not active
        or sorted(set(active)) != active
        or any(g not in range(8) or not groups[g] for g in active)
    ):
        raise ValueError(f"Invalid requested replacement groups: {active}")
    for g in range(8):
        if g not in active:
            groups[g] = torch.nn.ModuleList()
    selection["active_groups"] = active
    loop_ffn = cfg.get("wrr_loop_ffn", selection.get("wrr_loop_ffn", False))
    if type(loop_ffn) is not bool:
        raise ValueError("wrr_loop_ffn must be a boolean")
    if loop_ffn or "wrr_loop_ffn" in selection:
        for group in groups:
            for block in group:
                block.set_wrr_loop_ffn(loop_ffn)
        selection["wrr_loop_ffn"] = loop_ffn
    torch.manual_seed(cfg["seed"])
    profile = {"profile": cfg, "source_sha256": digest, "variant": variant}
    caches = {}
    for split, count in (("train", cfg["train_sequences"]), ("validation", cfg["dev_sequences"])):
        records = load_records(split)
        if count is None:
            if any(not 1 < len(record["ids"]) <= cfg["max_sequence_tokens"] for record in records):
                raise ValueError(f"{split} has episodes outside the configured context limit")
            random.Random(cfg["seed"]).shuffle(records)
        else:
            records = sample_records(records, count, cfg["max_sequence_tokens"], cfg["seed"])
        profile[f"{split}_tokens"] = sum(len(record["ids"]) for record in records)
        profile[f"{split}_sequence_sha256"] = [
            hashlib.sha256(json.dumps(record["ids"]).encode()).hexdigest() for record in records
        ]
        if interval or args.resume_global is not None:
            profile[f"{split}_assistant_sha256"] = [
                hashlib.sha256(bytes(record["assistant"])).hexdigest() for record in records
            ]
        global_only = split == "train" and not cfg["progressive"]
        stream_split = "stream_teacher" if split == "train" else "stream_validation"
        streaming = cfg.get(stream_split, False)
        cache_factory = StreamingTeacher if streaming else teacher_cache
        emit(
            "network_cache_prepare",
            step=0,
            split=split,
            sequences=len(records),
            tokens=profile[f"{split}_tokens"],
            streaming=streaming,
        )
        caches[split] = cache_factory(
            teacher, records, cfg["chunk_tokens"], global_only=global_only
        )
        emit("network_cache_ready", step=0, split=split, streaming=streaming)
    if set(profile["train_sequence_sha256"]) & set(profile["validation_sequence_sha256"]):
        raise ValueError("Identical sequences found in train and dev")
    if args.resume_sequential:
        for key in ("variant", "train_sequence_sha256", "validation_sequence_sha256"):
            if profile[key] != old_profile[key]:
                raise ValueError(f"Resume input differs from the original run: {key}")
        profile["resume_stage"] = "sequential"
        profile["resume_step"] = manifest["step"]
    atomic_json(ROOT / "runs/network-profile.json", profile)
    train, dev = caches["train"], caches["validation"]
    if args.resume_sequential:
        step, best = manifest["step"], manifest["dev"]
        expected = len(active) * cfg["sequential_epochs"] * len(train)
        if step != expected:
            raise ValueError(f"Sequential checkpoint step {step} does not match {expected}")
        emit("network_resume", step=step, phase="sequential")
    else:
        step = 0
        best = validate(teacher, groups, dev, cfg, step, "assembled")
        save_stage(ROOT, "assembled", groups, selection, best, step)
        if cfg["progressive"]:
            for g in active:
                step, best = train_unit(
                    teacher, groups, train, dev, cfg, "sequential", g, step, best
                )
            save_stage(ROOT, "sequential", groups, selection, best, step)
    if cfg["progressive"]:
        drift = [best[f"boundary_nmse_{g}"] + best[f"output_nmse_{g + 1}"] for g in range(7)]
        pairs = [g for g in active if g + 1 in active]
        selected = sorted(pairs, key=lambda g: (-drift[g], g))[: cfg["pair_count"]]
        for g in sorted(selected):
            step, best = train_unit(teacher, groups, train, dev, cfg, "pair", g, step, best)
        save_stage(ROOT, "pairwise", groups, selection, best, step)

    def save_global_candidate(candidate_step, metrics):
        save_stage(
            ROOT, f"global-candidate-{candidate_step}", groups, selection, metrics, candidate_step
        )

    step, best = train_unit(
        teacher,
        groups,
        train,
        dev,
        cfg,
        "global",
        0,
        step,
        best,
        on_candidate=save_global_candidate if cfg.get("save_global_candidates", False) else None,
        recovery_identity=hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
        if interval or args.resume_global is not None
        else None,
        resume_pointer=args.resume_global,
    )
    save_stage(ROOT, "global", groups, selection, best, step)
    emit("network_complete", step=step, **best)


if __name__ == "__main__":
    main()
