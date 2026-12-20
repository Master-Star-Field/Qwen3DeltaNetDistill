import json
import math
import time
import argparse
import traceback
from pathlib import Path

import torch
from torch import nn

from occ_distill.data.prepare import load_records
from occ_distill.models.blocks import (
    State,
    load_teacher,
    make_batches,
    narrow_block,
    batch_tensors,
    block_forward,
    group_forward,
    masks_and_rope,
)
from occ_distill.runtime.paths import CONFIG_ROOT
from occ_distill.runtime.events import ROOT, emit, status, atomic_json
from occ_distill.models.full_width import ARCHITECTURE_ID, FullWidthDecoder, selected_variant
from occ_distill.training.initialize import initialize
from occ_distill.training.checkpoints import save_checkpoint


def learning_rate(tokens, total, peak):
    fraction = min(tokens / total, 1.0)

    if fraction < 0.05:
        return peak * max(fraction / 0.05, 0.02)

    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (fraction - 0.05) / 0.95)))


def optimizer_for(group):
    return torch.optim.AdamW(
        group.parameters(), lr=2e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, fused=True
    )


def restore_groups(teacher, config, selection_path=None):
    selections = json.loads((selection_path or ROOT / "runs/channel-selection.json").read_text())
    variant = selected_variant(selections)
    if variant is not None:
        return nn.ModuleList(
            nn.ModuleList([FullWidthDecoder(teacher.layers[4 * group], variant)])
            for group in range(8)
        )

    groups = nn.ModuleList()

    for group in range(8):
        blocks = nn.ModuleList()

        for within in range(3):
            idx = 4 * group + within
            item = selections[str(idx)]
            block = narrow_block(
                teacher.layers[idx],
                config,
                torch.tensor(item["q_indices"]),
                torch.tensor(item["value_indices"]),
                torch.tensor(item["ffn_indices"]),
                idx,
            )
            blocks.append(block)

        groups.append(blocks)

    return groups


def local_batch(teacher, groups, records, pad_id, training=True, update_tokens=None):
    ids, lengths, _ = batch_tensors(records, pad_id)
    count = int(lengths.sum())
    teacher_state = State()
    states = [State() for _ in groups]
    errors = torch.zeros(8, device="cuda", dtype=torch.float64)
    changes = torch.zeros_like(errors)

    chunk = getattr(groups[0][0], "training_chunk_tokens", 2048)
    for offset in range(0, ids.shape[1], chunk):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hidden, valid, attention, rope = masks_and_rope(
                teacher, ids[:, offset : offset + chunk], lengths, offset
            )

        for group in range(8):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                entry = hidden.detach()

                for within in range(3):
                    hidden = block_forward(
                        teacher.layers[4 * group + within],
                        hidden,
                        teacher_state,
                        valid,
                        attention,
                        rope,
                    )

                target = hidden.detach()
                changes[group] += (
                    ((target.float() - entry.float()).square() * valid[..., None]).sum().double()
                )

            with torch.set_grad_enabled(training), torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = group_forward(groups[group], entry, states[group], valid)
                squared = ((prediction.float() - target.float()).square() * valid[..., None]).sum()
                loss = squared / ((update_tokens or count) * 2560)

            errors[group] += squared.detach().double()

            if training:
                loss.backward()

            states[group].detach()

            if group < 7:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    hidden = block_forward(
                        teacher.layers[4 * group + 3], hidden, teacher_state, valid, attention, rope
                    )

        teacher_state.detach()

    normalizers = changes / (count * 2560)

    return errors, changes, normalizers, count


def micro_batches(records):
    protocol = json.loads((CONFIG_ROOT / "training.json").read_text(encoding="utf-8"))
    size = protocol.get("execution", {}).get("training_microbatch_conversations", len(records))
    for offset in range(0, len(records), size):
        yield records[offset : offset + size]


@torch.no_grad()
def validate(teacher, groups, pad_id, tag):
    status("Validating hidden reconstruction", message=tag)
    errors = torch.zeros(8, device="cuda", dtype=torch.float64)
    changes = torch.zeros_like(errors)

    for batch in make_batches(load_records("validation")):
        for microbatch in micro_batches(batch):
            e, c, _, _ = local_batch(teacher, groups, microbatch, pad_id, training=False)
            errors += e
            changes += c

    losses = (errors / changes.clamp_min(1e-8)).tolist()
    emit("validation", message=tag, losses=losses, tokens=128000)
    atomic_json(
        ROOT / "runs/current" / f"validation-{tag}.json", {"losses": losses, "tokens": 128000}
    )

    return losses


def run_local(teacher, groups, optimizers, pad_id, progress):
    batches = make_batches(load_records("train"))
    tokens = progress.get("tokens", 0)
    step = progress.get("next_batch", 0)
    next_save = (tokens // 1000000 + 1) * 1000000
    half_done = tokens >= 4000000
    started = time.monotonic()

    for batch_idx in range(step, len(batches)):
        begin = time.monotonic()
        batch = batches[batch_idx]

        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)

        status(
            "Training hidden reconstruction",
            message=f"Update {batch_idx + 1}/{len(batches)} · all eight groups",
            tokens=tokens,
        )
        count = sum(len(row["ids"]) for row in batch)
        errors = torch.zeros(8, device="cuda", dtype=torch.float64)
        changes = torch.zeros_like(errors)
        for microbatch in micro_batches(batch):
            e, c, _, _ = local_batch(teacher, groups, microbatch, pad_id, update_tokens=count)
            errors += e
            changes += c
        norms = changes / (count * 2560)
        losses = (errors / changes.clamp_min(1e-8)).tolist()
        lr = learning_rate(tokens + count, 8000000, 2e-4)
        gradients = []

        for group, optimizer, norm in zip(groups, optimizers, norms, strict=False):
            for parameter in group.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(norm.float().clamp_min(1e-8))

            gradient = torch.nn.utils.clip_grad_norm_(
                group.parameters(), 1.0, error_if_nonfinite=True
            )
            gradients.append(float(gradient))

            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            optimizer.step()

        tokens += count
        torch.cuda.synchronize()
        seconds = time.monotonic() - begin
        emit(
            "step",
            phase="local",
            step=batch_idx + 1,
            tokens=tokens,
            total_tokens=8000000,
            batch_tokens=count,
            batch_size=len(batch),
            losses=losses,
            gradient_norms=gradients,
            learning_rate=lr,
            seconds=seconds,
            tokens_per_second=count / seconds,
            peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30,
        )
        progress = {"phase": "local", "tokens": tokens, "next_batch": batch_idx + 1}

        if tokens >= next_save or batch_idx + 1 == len(batches):
            milestone = (tokens >= 4000000 and not half_done) or batch_idx + 1 == len(batches)
            name = "local-complete" if batch_idx + 1 == len(batches) else f"local-{tokens:08d}"
            save_checkpoint(groups, optimizers, name, progress, milestone=milestone)

            if milestone:
                validate(
                    teacher,
                    groups,
                    pad_id,
                    "local-complete" if tokens == 8000000 else "local-halfway",
                )
                half_done = True

            next_save = (tokens // 1000000 + 1) * 1000000

    emit("phase_complete", phase="local", tokens=tokens, seconds=time.monotonic() - started)

    return {"phase": "prediction", "group": 0, "tokens": 0, "next_batch": 0}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local-only", action="store_true")
    mode.add_argument("--initialize-only", action="store_true")
    mode.add_argument("--prediction-only", action="store_true")
    parser.add_argument(
        "--resume", type=Path, help="Completed checkpoint directory, including READY."
    )
    args = parser.parse_args()
    torch.manual_seed(2926)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    status(
        "Loading teacher", message="Pinned OCC text backbone, BF16 weights, optimized GDN kernels"
    )
    teacher, config = load_teacher(ROOT)
    pad_id = json.loads((ROOT / "data/manifest.json").read_text())["pad_id"]
    from occ_distill.training.checkpoints import resolve_checkpoint

    folder = resolve_checkpoint(args.resume)

    if args.prediction_only and folder is None:
        parser.error("Prediction matching requires the completed reconstruction checkpoint.")

    protocol = json.loads((CONFIG_ROOT / "training.json").read_text())
    architecture = protocol["placement_plan"]["architecture"]
    variant = architecture.get("variant") if architecture.get("id") == ARCHITECTURE_ID else None
    if folder is not None:
        choices = json.loads((folder / "channel-selection.json").read_text())
        if variant != selected_variant(choices):
            raise ValueError("Checkpoint architecture does not match the training protocol.")
        checkpoint = torch.load(folder / "training.pt", map_location="cpu", weights_only=True)
        atomic_json(ROOT / "runs/channel-selection.json", choices)
        groups = restore_groups(teacher, config, folder / "channel-selection.json")
        groups.load_state_dict(checkpoint["groups"])
        optimizers = [optimizer_for(group) for group in groups]

        saved_optimizers = checkpoint["optimizers"]
        if checkpoint.get("optimizer_external"):
            optimizer_path = folder / "optimizer.pt"
            if not optimizer_path.exists():
                raise FileNotFoundError(
                    f"Optimizer state is only retained for the latest checkpoint: {folder}"
                )
            saved_optimizers = torch.load(optimizer_path, map_location="cpu", weights_only=True)

        if saved_optimizers:
            for optimizer, saved in zip(optimizers, saved_optimizers, strict=True):
                optimizer.load_state_dict(saved)
        del saved_optimizers

        progress = checkpoint["progress"]
        torch.set_rng_state(checkpoint["rng"])
        torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        del checkpoint
        emit("resumed", message=str(folder), progress=progress)
    else:
        if variant is not None:
            atomic_json(
                ROOT / "runs/channel-selection.json",
                {"architecture": ARCHITECTURE_ID, "variant": variant},
            )
            groups = restore_groups(teacher, config)
        else:
            groups = initialize(teacher, config)
        optimizers = [optimizer_for(group) for group in groups]
        progress = {"phase": "local", "tokens": 0, "next_batch": 0}
        save_checkpoint(groups, None, "initialized", progress, milestone=True)
        validate(teacher, groups, pad_id, "initialized")

    if args.prediction_only and progress["phase"] == "local" and progress["tokens"] < 8000000:
        parser.error("Finish reconstruction before matching predictions.")

    if progress["phase"] == "local" and progress["tokens"] == 0:
        if not (ROOT / "runs/current/validation-initialized.json").exists():
            validate(teacher, groups, pad_id, "initialized")

    if args.initialize_only:
        return

    completed_local = progress["phase"] == "local"

    if completed_local:
        progress = run_local(teacher, groups, optimizers, pad_id, progress)

    if completed_local and not (ROOT / "runs/current/validation-local-complete.json").exists():
        validate(teacher, groups, pad_id, "local-complete")

    if not args.local_only:
        from occ_distill.training.prediction import run_prediction

        run_prediction(teacher, groups, optimizers, pad_id, progress)

    status(
        "Training complete",
        message="All requested training phases finished. Checkpoint and validation results saved.",
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        status("Training failed", message=f"{type(error).__name__}: {error}")
        traceback.print_exc()

        raise
