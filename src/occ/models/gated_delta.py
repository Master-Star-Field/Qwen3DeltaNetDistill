"""Streaming Gated DeltaNet blocks for the two memory specifications."""

import math
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


class State(NamedTuple):
    memory: Tensor
    history: Tensor


def normalize(x: Tensor, eps: float = 1e-8) -> Tensor:
    return x * (x.square().sum(-1, keepdim=True) + eps).rsqrt()


def rms(x: Tensor, eps: float = 1e-5) -> Tensor:
    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()


def fold(x: Tensor, rows: int) -> Tensor:
    n = x.size(-1)
    pairs = n - rows
    if not pairs:
        return x
    return torch.cat(
        (
            x[..., : n - 2 * pairs],
            (x[..., n - 2 * pairs : n - pairs] + x[..., n - pairs :]) / math.sqrt(2),
        ),
        -1,
    )


class Address(nn.Module):
    def __init__(
        self,
        width: int,
        role: int,
        rows: int,
        sparse: bool = False,
        bank_grid: tuple[int, int] = (3, 4),
    ):
        super().__init__()
        self.width, self.role, self.rows = width, role, rows
        self.sparse = sparse
        if sparse:
            bank_a, bank_b = bank_grid
            rng = np.random.default_rng(71539)
            a, b, c = [np.linalg.qr(rng.standard_normal((width, width)))[0] for _ in range(3)]
            self.register_buffer(
                "banks",
                torch.tensor(
                    (a[:, :bank_a, None] + b[:, None, :bank_b]).reshape(width, bank_a * bank_b),
                    dtype=torch.float32,
                ),
            )
            self.register_buffer("inner", torch.tensor(c[:, :3], dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        if self.sparse:
            scores = (x @ self.banks * math.sqrt(self.width / 2)).topk(2, dim=-1)
            weights = (scores.values - scores.values[..., :1]).exp()
            base = x.new_zeros((*x.shape[:-1], self.banks.shape[-1])).scatter(
                -1, scores.indices, normalize(weights, 0)
            )
            features = x @ self.inner
        elif self.role == 1:
            return x
        else:
            base, features = x, x[..., : self.role - 1]
        role = normalize(
            torch.cat((torch.ones_like(x[..., :1]), math.sqrt(self.width) * features), -1)
        )
        address = (base.unsqueeze(-1) * role.unsqueeze(-2)).flatten(-2)
        # The original width-eight tri3 uses the unfurled product directly.
        if self.width == 8 and self.role == 3 and self.rows == 24:
            return address
        return normalize(fold(address, self.rows))


# kind, address role, reduction in rows, schedule
VARIANTS = {
    "sparse6": ("conv_sparse", 4, 3, "W"),
    "tri6": ("conv", 6, 3, "W"),
    "tri_stackbytes": ("conv", 4, 2, "W"),
    "stack3": ("conv", 1, 0, "W"),
    "wrr": ("lag", 6, 1, "WRR"),
    "ww": ("lag", 6, 3, "WW"),
    "wwr": ("lag", 6, 3, "WWR"),
    "sparse_lag": ("lag_sparse", 4, 1, "W"),
    "tri6_lag": ("lag", 6, 1, "W"),
    "tri3": ("lag", 3, 0, "W"),
    "stack3_lag": ("lag", 1, 0, "W"),
    "stack3_half": ("conv", 1, 0, "W"),
}


def update(memory: Tensor, key: Tensor, value: Tensor, alpha: Tensor, beta: Tensor) -> Tensor:
    decayed = memory * alpha.unsqueeze(-1)
    error = value - (decayed * key.unsqueeze(-1)).sum(-2)
    return decayed + key.unsqueeze(-1) * (beta * error).unsqueeze(-2)


class GatedDeltaBlock(nn.Module):
    def __init__(self, hidden: int, width: int, variant: str):
        super().__init__()
        kind, role, reduction, self.schedule = VARIANTS[variant]
        self.conv = kind.startswith("conv")
        self.width = width
        self.address = Address(
            width,
            role,
            (48 if kind.endswith("sparse") else width * role) - reduction,
            kind.endswith("sparse"),
        )
        self.project = nn.Linear(hidden, width * 4 + 2, bias=False)
        self.output = nn.Linear(width, hidden, bias=False)
        self.retention = nn.Parameter(torch.tensor([0.0, -3.0] if self.conv else [5.0, 0.4]))
        if self.conv:
            taps = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]).repeat_interleave(width, 0)
            self.taps = nn.Parameter(taps)
            self.gain = nn.Parameter(torch.ones(width))
        with torch.no_grad():
            self.project.weight.normal_(std=hidden**-0.5)
            self.project.weight[:width].copy_(self.project.weight[width : 2 * width])
            self.output.weight.normal_(std=width**-0.5)

    def initial_state(self, x: Tensor) -> State:
        batch = x.size(0)
        history = (
            (batch, 3 * self.width) if self.conv else (batch, self.schedule.count("W"), self.width)
        )
        return State(x.new_zeros((batch, self.address.rows, self.width)), x.new_zeros(history))

    def step(self, h: Tensor, state: State) -> tuple[Tensor, State]:
        memory, history = state
        next_keys = []
        d = self.width
        for action in self.schedule:
            f = self.project(rms(h))
            qkv, gate, a, b = f.split((3 * d, d, 1, 1), -1)
            if self.conv:
                raw = qkv
                qkv = F.silu(raw * self.taps[:, 0] + history * self.taps[:, 1])
                history = raw
            q, key, value = qkv.chunk(3, -1)
            query = self.address(normalize(q, 1e-6))
            if action == "W":
                alpha = (
                    (-self.retention[0].exp() * F.softplus(a + self.retention[1])).exp()
                    if self.conv
                    else (a + self.retention[0]).sigmoid()
                )
                if not self.conv:
                    next_keys.append(normalize(key, 1e-6))
                    key = history[:, len(next_keys) - 1]
                    b = b + self.retention[1]
                else:
                    key = normalize(key, 1e-6)
                address = self.address(key)
                if self.address.sparse and not self.conv:
                    address = address * key.ne(0).any(-1, keepdim=True)
                memory = update(memory, address, value, alpha, b.sigmoid())
            read = (memory * query.unsqueeze(-1)).sum(-2)
            signal = (
                F.silu(gate) * self.gain * rms(read)
                if self.conv
                else gate.sigmoid() * rms(read, 1e-3)
            )
            h = h + self.output(signal)
        return h, State(memory, history if self.conv else torch.stack(next_keys, dim=1))

    def forward(
        self, x: Tensor, state: State | None = None, mask: Tensor | None = None
    ) -> tuple[Tensor, State]:
        if state is None:
            state = self.initial_state(x)
        outputs = []
        for index, token in enumerate(x.unbind(1)):
            output, candidate = self.step(token, state)
            if mask is not None:
                keep = mask[:, index, None, None]
                state = State(
                    torch.where(keep, candidate.memory, state.memory),
                    torch.where(
                        keep.squeeze(-1) if self.conv else keep, candidate.history, state.history
                    ),
                )
            else:
                state = candidate
            outputs.append(output)
        return (torch.stack(outputs, dim=1) if outputs else x), state


class MemoryLayers(nn.Module):
    def __init__(self, variant: str, hidden: int, width: int):
        super().__init__()
        depth = 3 if variant.startswith("stack3") else 1
        self.blocks = nn.ModuleList(GatedDeltaBlock(hidden, width, variant) for _ in range(depth))

    def forward(
        self, x: Tensor, states: tuple[State, ...] | None = None, mask: Tensor | None = None
    ) -> tuple[Tensor, tuple[State, ...]]:
        result = []
        for index, block in enumerate(self.blocks):
            x, state = block(x, None if states is None else states[index], mask)
            result.append(state)
        return x, tuple(result)
