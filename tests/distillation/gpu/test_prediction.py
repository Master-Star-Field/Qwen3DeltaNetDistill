import json

from occ_distill.models.blocks import (
    State,
    load_teacher,
    narrow_block,
    block_forward,
    masks_and_rope,
)
from occ_distill.runtime.events import ROOT, atomic_json
from occ_distill.training.prediction import chunked_kl, prediction_mask, prediction_batch

import torch
import torch.nn.functional as F
from torch import nn


def test_prediction_positions_across_chunk_boundary():
    assistant = torch.tensor(
        [[False, False, True, True, False, True], [False, True, True, False, False, False]]
    )
    lengths = torch.tensor([6, 3])
    assert prediction_mask(assistant, lengths, 0, 3).tolist() == [
        [False, True, True],
        [True, True, False],
    ]
    assert prediction_mask(assistant, lengths, 3, 3).tolist() == [
        [False, True, False],
        [False, False, False],
    ]


def test_tiled_kl_gradient_matches_dense():
    torch.manual_seed(2926)
    teacher = torch.randn(2, 17, 64, device="cuda", dtype=torch.bfloat16)
    student = torch.randn_like(teacher).requires_grad_()
    embedding = torch.randn(257, 64, device="cuda", dtype=torch.bfloat16) * 0.1
    mask = torch.rand(2, 17, device="cuda") > 0.3
    count = int(mask.sum())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        log_teacher = F.log_softmax(F.linear(teacher[mask], embedding).float(), -1)
        log_student = F.log_softmax(F.linear(student[mask], embedding).float(), -1)
        dense = (log_teacher.exp() * (log_teacher - log_student)).sum() / count
    (expected,) = torch.autograd.grad(dense, student)
    value, scored = chunked_kl(teacher, student, embedding, mask, count, tile_size=7)
    assert scored == count
    torch.testing.assert_close(value / count, dense.detach().double(), atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(student.grad, expected, atol=3e-5, rtol=0.02)


def test_full_teacher_chunk_replay_matches_hf_forward():
    torch.manual_seed(2926)
    teacher, _ = load_teacher(ROOT)
    ids = torch.randint(0, 20000, (2, 256), device="cuda")
    lengths = torch.tensor([256, 201], device="cuda")
    valid_full = torch.arange(256, device="cuda")[None, :] < lengths[:, None]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected = teacher(
            input_ids=ids, attention_mask=valid_full, use_cache=False
        ).last_hidden_state
        state = State()
        outputs = []
        for offset in [0, 128]:
            hidden, valid, attention, rope = masks_and_rope(
                teacher, ids[:, offset : offset + 128], lengths, offset
            )
            for block in teacher.layers:
                hidden = block_forward(block, hidden, state, valid, attention, rope)
            outputs.append(teacher.norm(hidden))
            state.detach()
        actual = torch.cat(outputs, dim=1)
    relative = float(
        (actual[valid_full].float() - expected[valid_full].float()).square().mean().sqrt()
        / expected[valid_full].float().square().mean().sqrt()
    )
    assert relative < 0.03, relative
    atomic_json(
        ROOT / "runs/full-replay-check.json", {"relative_rmse": relative, "padded_batch": True}
    )


def test_prediction_backward_through_frozen_suffix():
    teacher, config = load_teacher(ROOT)
    choices = json.loads((ROOT / "runs/channel-selection.json").read_text())
    group = nn.ModuleList()
    for idx in range(3):
        item = choices[str(idx)]
        group.append(
            narrow_block(
                teacher.layers[idx],
                config,
                torch.tensor(item["q_indices"]),
                torch.tensor(item["value_indices"]),
                torch.tensor(item["ffn_indices"]),
                idx,
            )
        )
    record = {"ids": [42] * 2050, "assistant": [0] * 1900 + [1] * 150}
    value, scored, tokens = prediction_batch(teacher, group, 0, [record], 248044)
    assert scored == 150 and tokens == 2050
    assert torch.isfinite(torch.tensor(value))
    gradients = [parameter.grad for parameter in group.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert all(parameter.grad is None for parameter in teacher.parameters())
    atomic_json(
        ROOT / "runs/prediction-backward-check.json",
        {
            "finite": True,
            "tokens": tokens,
            "scored": scored,
            "forward_kl": value / scored,
            "teacher_unchanged": True,
        },
    )
