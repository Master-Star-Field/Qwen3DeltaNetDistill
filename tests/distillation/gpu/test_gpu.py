from occ_distill.models.blocks import State, load_teacher, narrow_block, group_forward
from occ_distill.runtime.events import ROOT, atomic_json

import torch

from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet


def relative_error(a, b):
    return float(
        (a.float() - b.float()).square().mean().sqrt()
        / b.float().square().mean().sqrt().clamp_min(1e-6)
    )


def test_native_equivalence_chunk_state_and_backward():
    torch.manual_seed(2926)
    torch.set_num_threads(8)
    teacher, config = load_teacher(ROOT)
    block = teacher.layers[0]
    native = Qwen3_5GatedDeltaNet(config, 0).cuda().bfloat16().eval()
    native.load_state_dict(block.linear_attn.state_dict())
    x = torch.randn(2, 256, 2560, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        expected = native(x)
        actual = block.linear_attn(x, cache=State())
        native_error = relative_error(actual, expected)
        assert native_error < 0.025, native_error
        state = State()
        chunks = [
            block.linear_attn(x[:, :128], cache=state),
            block.linear_attn(x[:, 128:], cache=state),
        ]
        chunk_error = relative_error(torch.cat(chunks, 1), actual)
        assert chunk_error < 0.02, chunk_error
        assert state.recurrent[0].dtype == torch.float32

    q = torch.cat([torch.arange(64) + 128 * head for head in range(16)])
    v = torch.cat([torch.arange(64) + 128 * head for head in range(32)])
    student = narrow_block(block, config, q, v, torch.arange(4096), 0)
    assert sum(parameter.numel() for parameter in student.parameters()) == 157842816 // 3
    optimizer = torch.optim.AdamW(student.parameters(), lr=2e-4, fused=True)
    original = block.input_layernorm.weight.detach().clone()
    state = State()
    for start in [0, 128]:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = group_forward(
                [student],
                x[:, start : start + 128],
                state,
                torch.ones(2, 128, device="cuda", dtype=torch.bool),
            )
            loss = y.float().square().mean()
        loss.backward()
        state.detach()
    gradients = [parameter.grad for parameter in student.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert any(gradient.abs().max() > 0 for gradient in gradients)
    optimizer.step()
    assert torch.equal(original, block.input_layernorm.weight)
    assert all(parameter.grad is None for parameter in teacher.parameters())
    report = {
        "native_relative_rmse": native_error,
        "chunk_relative_rmse": chunk_error,
        "finite_backward": True,
        "teacher_unchanged": True,
        "student_parameters": sum(parameter.numel() for parameter in student.parameters()),
    }
    atomic_json(ROOT / "runs/gpu-checks.json", report)
    print(report)
