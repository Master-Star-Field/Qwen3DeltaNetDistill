"""One full-width, depth-recurrent GatedDeltaNet cell per replaced OCC group.

The six large projection matrices are optimized jointly across all iterations.
Two fixed, lossy INT8 offsets specialize each shared matrix by depth. Small
normalizers, gates and convolution taps remain depth-specific. The cell runs
a parallel sequence scan at each depth, with separated causal histories.
"""

import copy
from types import SimpleNamespace
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

ARCHITECTURE = "occ-relaxed-loop-delta-v1"
DEFAULT_SCHEDULE = (0, 1, 2)
PROJECTIONS = (
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


def reference_expand(core, codes, scales, group):
    delta = codes.view(-1, group).float() * scales.reshape(-1, 1).float()
    return (core.float() + delta.view_as(core)).to(core.dtype)


class _Expand(torch.autograd.Function):
    """The offset is fixed, hence d(core + offset)/d(core) is the identity."""

    @staticmethod
    def forward(ctx, core, codes, scales, group):
        from occ_distill.models.loop_delta_kernel import expand

        return expand(core, codes, scales, group)

    @staticmethod
    def backward(ctx, grad):
        return grad, None, None, None


class LoopLinear(nn.Module):
    """All three calls update the same full matrix, with no free per-depth matrix."""

    def __init__(self, source, group_size, *, trainable):
        super().__init__()
        if source.bias is not None or group_size not in (16, 32, 64, 128):
            raise ValueError("Expected a bias-free projection and a supported offset group")
        rows, cols = source.weight.shape
        if cols % group_size:
            raise ValueError("A quantization group cannot cross output rows")
        device = source.weight.device
        self.group_size = group_size
        self.fused = device.type == "cuda"
        self.decode_batches = ()
        self.decode_layout = None
        self.forward_dtype = source.weight.dtype
        self.weight = nn.Parameter(
            torch.empty_like(
                source.weight, dtype=torch.float32 if trainable else source.weight.dtype
            ),
            requires_grad=trainable,
        )
        self.register_buffer("codes", torch.empty(2, rows, cols, dtype=torch.int8, device=device))
        self.register_buffer(
            "scales",
            torch.empty(2, rows, cols // group_size, dtype=self.forward_dtype, device=device),
        )

    @torch.no_grad()
    def initialize(self, weights, hard_shared):
        if len(weights) != 3 or any(w.shape != self.weight.shape for w in weights):
            raise ValueError("Expected three compatible full-width teacher projections")
        if type(hard_shared) is not int or not 0 <= hard_shared < self.group_size:
            raise ValueError("Bad number of shared coordinates")
        # Work in row tiles to bound peak scratch on the larger FFN projections.
        for start in range(0, self.weight.shape[0], 1024):
            rows = slice(start, start + 1024)
            base, second, third = (w[rows].float().reshape(-1, self.group_size) for w in weights)
            offsets = torch.stack((second - base, third - base))
            if hard_shared:
                # The least depth-sensitive coefficients have no offset at any iteration.
                distance = offsets.square().sum(0) + (second - third).square()
                common = distance.topk(hard_shared, dim=1, largest=False).indices
                mean = (base + second + third) / 3
                base = base.scatter(1, common, mean.gather(1, common))
                offsets.scatter_(2, common[None].expand(2, -1, -1), 0.0)
            scale = (offsets.abs().amax(-1) / 127).to(self.scales.dtype)
            codes = (offsets / scale.float().clamp_min(1e-30)[..., None]).round().clamp(-127, 127)
            self.weight[rows].copy_(base.view_as(self.weight[rows]))
            self.codes[:, rows].copy_(codes.reshape_as(self.codes[:, rows]))
            self.scales[:, rows].copy_(scale.reshape_as(self.scales[:, rows]))

    def effective(self, depth):
        if depth not in DEFAULT_SCHEDULE:
            raise ValueError(f"Unknown iteration {depth}")
        core = self.weight.to(self.forward_dtype)
        if depth == 0:
            return core
        args = core, self.codes[depth - 1], self.scales[depth - 1], self.group_size
        if self.fused and core.is_cuda:
            return _Expand.apply(*args)
        return reference_expand(*args)

    def forward(self, hidden, *, depth):
        if (
            self.decode_batches
            and depth in (1, 2)
            and hidden.ndim == 3
            and hidden.shape[1] == 1
            and hidden.shape[0] in self.decode_batches
            and torch.is_inference_mode_enabled()
        ):
            if self.decode_layout is not None:
                from occ_distill.models.loop_partition import specialized

                return specialized(
                    hidden,
                    self.weight,
                    self.codes[depth - 1],
                    self.scales[depth - 1],
                    self.group_size,
                    self.decode_layout[hidden.shape[0]],
                )
            from occ_distill.models.loop_decode import project

            return project(
                hidden, self.weight, self.codes[depth - 1], self.scales[depth - 1], self.group_size
            )
        return F.linear(hidden, self.effective(depth))


class DepthGates(nn.Module):
    """Small, immutable per-iteration controls. No large projection or original decoder."""

    def __init__(self, source):
        super().__init__()
        attn = source.linear_attn
        self.input_norm = copy.deepcopy(source.input_layernorm)
        self.ffn_norm = copy.deepcopy(source.post_attention_layernorm)
        for key in ("in_proj_a", "in_proj_b", "conv1d", "norm"):
            setattr(self, key, copy.deepcopy(getattr(attn, key)))
        for key in ("A_log", "dt_bias"):
            self.register_buffer(key, getattr(attn, key).detach().clone())
        self.requires_grad_(False)


class LoopDeltaDecoder(nn.Module):
    block_type = "linear_attention"

    def __init__(self, source, group_size, *, originals=None, hard_shared=1):
        super().__init__()
        attn = source.linear_attn
        self.layer_idx = attn.layer_idx
        self.schedule = DEFAULT_SCHEDULE
        if originals is not None and (
            len(originals) != 3
            or any(
                block.block_type != "linear_attention"
                or block.linear_attn.layer_idx != self.layer_idx + i
                for i, block in enumerate(originals)
            )
        ):
            raise ValueError("Loop replacement requires three successive GatedDeltaNet blocks")
        self.geometry = {
            k: getattr(attn, k)
            for k in (
                "conv_dim",
                "conv_kernel_size",
                "key_dim",
                "value_dim",
                "num_k_heads",
                "head_k_dim",
                "num_v_heads",
                "head_v_dim",
            )
        }
        self.gates = nn.ModuleList(
            DepthGates(block) for block in (originals if originals is not None else (source,) * 3)
        )
        self.projections = nn.ModuleDict()
        for path in PROJECTIONS:
            module = LoopLinear(
                source.get_submodule(path), group_size, trainable=originals is not None
            )
            if originals is not None:
                module.initialize([b.get_submodule(path).weight for b in originals], hard_shared)
            self.projections[path.split(".")[-1]] = module
        self.input_mix = nn.Parameter(
            torch.zeros(2, device=attn.in_proj_a.weight.device), requires_grad=originals is not None
        )

    def set_schedule(self, schedule):
        schedule = tuple(schedule)
        if schedule not in (DEFAULT_SCHEDULE, (0, 2), (0, 1), (1, 2)):
            raise ValueError("Only validated two- and three-pass loop schedules are supported")
        self.schedule = schedule

    def allocate_state(self, batch, device, dtype):
        spec = self.geometry
        recurrent = {}
        conv = {}
        for depth in self.schedule:
            key = self.layer_idx + depth
            recurrent[key] = torch.zeros(
                batch,
                spec["num_v_heads"],
                spec["head_k_dim"],
                spec["head_v_dim"],
                device=device,
                dtype=torch.float32,
            )
            conv[key] = torch.zeros(
                batch,
                spec["conv_dim"],
                spec["conv_kernel_size"] - 1,
                device=device,
                dtype=dtype,
            )
        return recurrent, conv

    def _view(self, depth):
        controls = self.gates[depth]
        return SimpleNamespace(
            **self.geometry,
            layer_idx=self.layer_idx + depth,
            in_proj_a=controls.in_proj_a,
            in_proj_b=controls.in_proj_b,
            conv1d=controls.conv1d,
            norm=controls.norm,
            A_log=controls.A_log,
            dt_bias=controls.dt_bias,
            in_proj_qkv=partial(self.projections["in_proj_qkv"], depth=depth),
            in_proj_z=partial(self.projections["in_proj_z"], depth=depth),
            out_proj=partial(self.projections["out_proj"], depth=depth),
        )

    def _iterate(self, hidden, depth, cache, valid, scan):
        controls = self.gates[depth]
        view = self._view(depth)
        update = scan(view, controls.input_norm(hidden), cache=cache, attention_mask=valid)
        hidden = hidden + update
        x = controls.ffn_norm(hidden)
        gate = self.projections["gate_proj"](x, depth=depth)
        up = self.projections["up_proj"](x, depth=depth)
        return hidden + self.projections["down_proj"](F.silu(gate) * up, depth=depth)

    def loop(self, hidden, cache, valid, scan):
        initial = hidden
        for index, depth in enumerate(self.schedule):
            if index:
                # Start with identity input transport. Fit the mixing coefficient on clean train.
                mix = self.input_mix[index - 1].to(hidden.dtype).tanh()
                hidden = torch.lerp(hidden, initial, mix)
            hidden = self._iterate(hidden, depth, cache, valid, scan)
        return hidden

    def forward(self, hidden, position_embeddings=None, attention_mask=None, cache=None):
        if cache is not None and hasattr(cache, "decode"):
            from occ_distill.evaluation.engine import inference_gdn as scan
        else:
            from occ_distill.models.blocks import gdn_forward as scan
        return self.loop(hidden, cache, attention_mask, scan)


def make_groups(teacher, selection, *, initialize):
    if selection.get("architecture") != ARCHITECTURE:
        raise ValueError("Unexpected loop checkpoint")
    active = selection["active_groups"]
    if not active or active != sorted(set(active)) or any(g not in range(8) for g in active):
        raise ValueError("Invalid loop group IDs")
    schedules = selection.get("schedules", {})
    groups = nn.ModuleList()
    for g in range(8):
        blocks = nn.ModuleList()
        if g in active:
            start = 4 * g
            cell = LoopDeltaDecoder(
                teacher.layers[start],
                selection["group_size"],
                originals=teacher.layers[start : start + 3] if initialize else None,
                hard_shared=selection["hard_shared"],
            )
            cell.set_schedule(schedules.get(str(g), DEFAULT_SCHEDULE))
            blocks.append(cell)
        groups.append(blocks)
    return groups


def load_meta_groups(teacher, selection, state):
    """Materialize an inference-only loop from empty decoder shapes and the student.

    All substituted teacher layers stay on meta. Training uses the original
    three real teacher layers when constructing the initial compressed cell.
    """
    reference = teacher.embed_tokens.weight
    if reference.is_meta or reference.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("A resident FP32/BF16 embedding is required")
    groups = make_groups(teacher, selection, initialize=False)
    expected = groups.state_dict()
    declared = dict(groups.named_parameters()) | dict(groups.named_buffers())
    if set(expected) != set(declared) or not all(v.is_meta for v in expected.values()):
        raise ValueError("The replacement requires empty templates and persistent state")
    if set(expected) != set(state):
        raise ValueError("Unexpected loop state keys")
    for key, meta in expected.items():
        value = state[key]
        if (
            not isinstance(value, torch.Tensor)
            or value.is_meta
            or value.layout != torch.strided
            or value.shape != meta.shape
            or (
                value.dtype not in (torch.float32, torch.bfloat16)
                if meta.is_floating_point()
                else value.dtype != meta.dtype
            )
        ):
            raise ValueError(f"Bad checkpoint tensor {key}")
    # Cast shapes before materialization, avoiding transient full-size FP32 weights.
    groups.to(dtype=reference.dtype)
    groups.to_empty(device=reference.device)
    groups.load_state_dict(state, strict=True)
    for module in groups.modules():
        if isinstance(module, LoopLinear):
            module.forward_dtype = reference.dtype
            module.fused = reference.is_cuda
    return groups.eval().requires_grad_(False)
