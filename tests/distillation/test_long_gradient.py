import sys
import types

import pytest
from occ_distill.training import network

import torch


@pytest.mark.filterwarnings("ignore:.*CUDA.*")
def test_global_gradient_can_cross_a_chunk_boundary(monkeypatch):
    class State:
        value = None

        def detach(self):
            if self.value is not None:
                self.value = self.value.detach()

    monkeypatch.setitem(
        sys.modules, "occ_distill.models.blocks", types.SimpleNamespace(State=State)
    )
    first = torch.nn.Parameter(torch.zeros(1, 1, 2))
    second = torch.nn.Parameter(torch.zeros(1, 1, 2))
    teacher = types.SimpleNamespace(
        embed_tokens=torch.nn.Embedding.from_pretrained(torch.eye(2)), norm=torch.nn.Identity()
    )

    def replace(_teacher, _groups, group, hidden, state, _valid):
        if group != 0:
            return hidden
        if state.value is None:
            state.value = first + hidden
            return state.value
        return hidden + state.value + second

    monkeypatch.setattr(network, "replacement", replace)
    monkeypatch.setattr(network, "attention", lambda _teacher, _group, hidden, *_: hidden)
    hidden = torch.zeros(1, 1, 2)
    monkeypatch.setattr(network, "geometry", lambda *_: (hidden, None, None, None))
    chunks = [
        network.Chunk(
            torch.ones(1, 1, dtype=torch.long),
            torch.ones(1, target_count, dtype=torch.long),
            (hidden,) * 8,
            (hidden,) * 8,
            (hidden,) * 8,
            hidden,
            torch.ones(1, target_count, dtype=torch.bool),
        )
        for target_count in (0, 1)
    ]
    config = dict(logit_tile=2, ce_weight=1.0, assistant_ce_only=True, hidden_weight=0.0)

    # CPU-only test of the actual training loop, with a differentiable recurrent toy block.
    network.sequence(teacher, None, chunks, config, phase="global", backward=True)
    torch.testing.assert_close(first.grad, torch.zeros_like(first))
    first.grad = second.grad = None
    network.sequence(
        teacher,
        None,
        chunks,
        dict(config, global_gradient_chunks=2),
        phase="global",
        backward=True,
    )
    torch.testing.assert_close(first.grad, second.grad)
    assert first.grad.abs().sum() > 0
