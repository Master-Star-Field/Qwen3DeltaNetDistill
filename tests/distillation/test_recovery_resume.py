import pytest
from occ_distill.training.recovery_resume import load_resume, save_resume

import torch


def test_recovery_restores_adam_update_and_checks_identity(tmp_path):
    torch.manual_seed(7)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    example = torch.randn(4, 3)

    def update(module, opt):
        opt.zero_grad(set_to_none=True)
        module(example).square().mean().backward()
        opt.step()

    update(model, optimizer)
    pointer = save_resume(tmp_path, model, optimizer, 1, "same-data")
    with pytest.raises(ValueError, match="does not match"):
        load_resume(pointer, "changed-data")
    state = load_resume(pointer, "same-data")
    assert state["step"] == 1
    resumed = torch.nn.Linear(3, 2)
    resumed.load_state_dict(state["groups"])
    resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=1.0)
    resumed_optimizer.load_state_dict(state["optimizer"])
    update(model, optimizer)
    update(resumed, resumed_optimizer)
    for expected, actual in zip(model.parameters(), resumed.parameters(), strict=True):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
    del state
    save_resume(tmp_path, model, optimizer, 2, "same-data")
    assert not (tmp_path / "step-1.pt").exists()
    (tmp_path / "step-2.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        load_resume(pointer, "same-data")
