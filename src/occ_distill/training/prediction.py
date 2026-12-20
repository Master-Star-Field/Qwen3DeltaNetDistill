import time

import torch
import torch.nn.functional as F

from occ_distill.data.prepare import load_records
from occ_distill.models.blocks import (
    State,
    make_batches,
    batch_tensors,
    block_forward,
    group_forward,
    masks_and_rope,
)
from occ_distill.runtime.events import ROOT, emit, status, atomic_json
from occ_distill.training.checkpoints import save_checkpoint
from occ_distill.training.reconstruction import learning_rate, micro_batches


def prediction_mask(assistant, lengths, offset, length):
    positions = torch.arange(offset, offset + length, device=assistant.device)
    targets = positions + 1
    bounded = targets.clamp_max(assistant.shape[1] - 1)

    return assistant[:, bounded] & (targets[None, :] < lengths[:, None])


def chunked_kl(
    teacher_hidden, student_hidden, embedding, mask, denominator, backward=True, tile_size=64
):
    """Differentiate one vocabulary tile at a time, then traverse the model graph once."""
    teacher = teacher_hidden.reshape(-1, teacher_hidden.shape[-1])
    student = student_hidden.reshape(-1, student_hidden.shape[-1])
    positions = mask.flatten().nonzero().flatten()
    gradient = torch.zeros_like(student) if backward else None
    total = torch.zeros((), device=student.device, dtype=torch.float64)

    for selected in positions.split(tile_size):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            teacher_log = F.log_softmax(F.linear(teacher[selected], embedding).float(), dim=-1)
            probabilities = teacher_log.exp()

        leaf = student[selected].detach().requires_grad_(backward)

        with torch.set_grad_enabled(backward), torch.autocast("cuda", dtype=torch.bfloat16):
            student_log = F.log_softmax(F.linear(leaf, embedding).float(), dim=-1)
            summed = (probabilities * (teacher_log - student_log)).sum()
            loss = summed / max(denominator, 1)

        total += summed.detach().double()

        if backward:
            (derivative,) = torch.autograd.grad(loss, leaf)
            gradient.index_copy_(0, selected, derivative)

    if backward and positions.numel():
        student_hidden.backward(gradient.reshape_as(student_hidden))

    return total, int(positions.numel())


def prediction_batch(
    teacher, group, group_id, records, pad_id, training=True, update_positions=None
):
    ids, lengths, assistant = batch_tensors(records, pad_id)
    eligible = int(prediction_mask(assistant, lengths, 0, ids.shape[1]).sum())
    teacher_state, hybrid_state = State(), State()
    total = torch.zeros((), device="cuda", dtype=torch.float64)
    scored = 0
    start = 4 * group_id

    chunk = getattr(group[0], "training_chunk_tokens", 2048)
    for offset in range(0, ids.shape[1], chunk):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            hidden, valid, attention, rope = masks_and_rope(
                teacher, ids[:, offset : offset + chunk], lengths, offset
            )

            for idx in range(start):
                hidden = block_forward(
                    teacher.layers[idx], hidden, teacher_state, valid, attention, rope
                )

            entry = hidden.detach()

            for idx in range(start, 32):
                hidden = block_forward(
                    teacher.layers[idx], hidden, teacher_state, valid, attention, rope
                )

            teacher_hidden = teacher.norm(hidden)

        mask = prediction_mask(assistant, lengths, offset, entry.shape[1])
        has_targets = bool(mask.any())

        with (
            torch.set_grad_enabled(training and has_targets),
            torch.autocast("cuda", dtype=torch.bfloat16),
        ):
            hidden = group_forward(group, entry, hybrid_state, valid)

            for idx in range(start + 3, 32):
                hidden = block_forward(
                    teacher.layers[idx], hidden, hybrid_state, valid, attention, rope
                )

            student_hidden = teacher.norm(hidden)

        loss, count = chunked_kl(
            teacher_hidden,
            student_hidden,
            teacher.embed_tokens.weight,
            mask,
            eligible if update_positions is None else update_positions,
            backward=training and has_targets,
        )
        total += loss
        scored += count
        teacher_state.detach()
        hybrid_state.detach()

    assert scored == eligible

    return float(total), scored, int(lengths.sum())


def validate_prediction(teacher, group, group_id, pad_id):
    status("Validating prediction matching", message=f"Group {group_id}, 128K validation tokens")
    loss, scored = 0.0, 0

    for batch in make_batches(load_records("validation"), max_batch=4):
        for microbatch in micro_batches(batch):
            value, count, _ = prediction_batch(
                teacher, group, group_id, microbatch, pad_id, training=False
            )
            loss += value
            scored += count

    result = {
        "group": group_id,
        "mean_forward_kl": loss / max(scored, 1),
        "assistant_positions": scored,
    }
    emit("prediction_validation", **result)
    atomic_json(ROOT / "runs/current" / f"prediction-validation-{group_id}.json", result)

    return result


def run_prediction(teacher, groups, optimizers, pad_id, progress):
    from occ_distill.training.diagnostics import collect_states

    collect_states(teacher)
    batches = make_batches(load_records("prediction"), max_batch=4)
    first_group = progress.get("group", 0)

    for group_id in range(first_group, 8):
        group, optimizer = groups[group_id], optimizers[group_id]
        tokens = progress.get("tokens", 0) if group_id == first_group else 0
        first_batch = progress.get("next_batch", 0) if group_id == first_group else 0

        for batch_idx in range(first_batch, len(batches)):
            begin = time.monotonic()
            status(
                "Matching teacher predictions",
                message=f"Group {group_id} · update {batch_idx + 1}/{len(batches)}",
                group=group_id,
            )
            optimizer.zero_grad(set_to_none=True)
            batch = batches[batch_idx]
            eligible = sum(sum(record["assistant"][1:]) for record in batch)
            loss, scored, count = 0.0, 0, 0
            for microbatch in micro_batches(batch):
                value, positions, tokens_in_microbatch = prediction_batch(
                    teacher, group, group_id, microbatch, pad_id, update_positions=eligible
                )
                loss += value
                scored += positions
                count += tokens_in_microbatch
            assert scored == eligible
            lr = learning_rate(tokens + count, 1000000, 5e-5)
            gradient = torch.nn.utils.clip_grad_norm_(
                group.parameters(), 1.0, error_if_nonfinite=True
            )

            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            if scored:
                optimizer.step()

            tokens += count
            torch.cuda.synchronize()
            seconds = time.monotonic() - begin
            emit(
                "prediction_step",
                group=group_id,
                step=batch_idx + 1,
                tokens=tokens,
                total_tokens=1000000,
                forward_kl=loss / max(scored, 1),
                assistant_positions=scored,
                gradient_norm=float(gradient),
                learning_rate=lr,
                seconds=seconds,
                tokens_per_second=count / seconds,
            )

        validate_prediction(teacher, group, group_id, pad_id)
        next_progress = {"phase": "prediction", "group": group_id + 1, "tokens": 0, "next_batch": 0}
        save_checkpoint(
            groups,
            optimizers,
            f"prediction-group-{group_id}-complete",
            next_progress,
            milestone=True,
        )
        emit("phase_complete", phase="prediction", group=group_id, tokens=tokens)
