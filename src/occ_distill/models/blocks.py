import json
import types
import inspect
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from fla.ops.gated_delta_rule import chunk_gated_delta_rule

from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5DecoderLayer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

_ATTENTION_CACHE_ARG = (
    "cache"
    if "cache" in inspect.signature(Qwen3_5DecoderLayer.forward).parameters
    else "past_key_values"
)


class State:
    def __init__(self):
        self.recurrent = {}
        self.conv = {}
        self.kv = {}

    def update(self, key, value, layer_idx, **kwargs):
        if layer_idx in self.kv:
            old_key, old_value = self.kv[layer_idx]
            key = torch.cat((old_key, key), dim=-2)
            value = torch.cat((old_value, value), dim=-2)

        self.kv[layer_idx] = (key, value)

        return key, value

    def detach(self):
        self.recurrent = {k: v.detach() for k, v in self.recurrent.items()}
        self.conv = {k: v.detach() for k, v in self.conv.items()}
        self.kv = {k: tuple(x.detach() for x in v) for k, v in self.kv.items()}


def gdn_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    """Native OCC parameterization with differentiable FLA and explicit chunk state."""

    if attention_mask is not None:
        hidden_states = hidden_states * attention_mask.unsqueeze(-1).to(hidden_states.dtype)

    batch, length, _ = hidden_states.shape
    raw = self.in_proj_qkv(hidden_states).transpose(1, 2)
    history = None if cache is None else cache.conv.get(self.layer_idx)
    history = (
        raw.new_zeros(batch, self.conv_dim, self.conv_kernel_size - 1)
        if history is None
        else history
    )
    joined = torch.cat((history, raw), dim=-1)
    mixed = F.silu(F.conv1d(joined, self.conv1d.weight, groups=self.conv_dim)).transpose(1, 2)

    if cache is not None:
        cache.conv[self.layer_idx] = joined[:, :, -(self.conv_kernel_size - 1) :].detach()

    q, k, v = mixed.split((self.key_dim, self.key_dim, self.value_dim), dim=-1)
    q = q.reshape(batch, length, self.num_k_heads, self.head_k_dim).contiguous()
    k = k.reshape(batch, length, self.num_k_heads, self.head_k_dim).contiguous()
    v = v.reshape(batch, length, self.num_v_heads, self.head_v_dim).contiguous()

    if getattr(self, "collect_qk", None) is not None:
        self.collect_qk(q, k)

    beta = self.in_proj_b(hidden_states).sigmoid()
    a = self.in_proj_a(hidden_states)
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
    initial = None if cache is None else cache.recurrent.get(self.layer_idx)
    out, state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g.contiguous(),
        beta=beta.contiguous(),
        initial_state=initial,
        output_final_state=cache is not None,
        use_qk_l2norm_in_kernel=True,
    )

    if cache is not None:
        cache.recurrent[self.layer_idx] = state

    z = self.in_proj_z(hidden_states).reshape(-1, self.head_v_dim)
    features = self.norm(out.reshape(-1, self.head_v_dim), z).reshape(batch, length, self.value_dim)

    return self.out_proj(features)


def patch_gdn(model):
    for module in model.modules():
        if hasattr(module, "in_proj_qkv") and hasattr(module, "head_k_dim"):
            module.forward = types.MethodType(gdn_forward, module)


def load_teacher(root, *, skip_layers=()):
    folder = Path((root / "runs/model-path.txt").read_text().strip())
    config = Qwen3_5TextConfig(**json.loads((folder / "config.json").read_text())["text_config"])
    config._attn_implementation = "sdpa"

    with torch.device("meta"):
        model = Qwen3_5TextModel(config)

    skipped_prefixes = tuple(f"layers.{index}." for index in skip_layers)
    weights = {}
    prefix = "model.language_model."

    for path in sorted(folder.glob("model-*.safetensors")):
        with safe_open(path, framework="pt", device="cuda") as stream:
            for name in stream.keys():
                if name.startswith(prefix):
                    key = name[len(prefix) :]
                    if not key.startswith(skipped_prefixes):
                        weights[key] = stream.get_tensor(name)

    if skipped_prefixes:
        expected_missing = {key for key in model.state_dict() if key.startswith(skipped_prefixes)}
        incompatible = model.load_state_dict(weights, assign=True, strict=False)
        if set(incompatible.missing_keys) != expected_missing or incompatible.unexpected_keys:
            raise RuntimeError(f"Unexpected checkpoint keys with skipped layers: {incompatible}")
    else:
        model.load_state_dict(weights, assign=True, strict=True)
    # RoPE buffers are nonpersistent, hence absent from the checkpoint.
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

    model.rotary_emb = Qwen3_5TextRotaryEmbedding(config).to("cuda")
    model.eval().requires_grad_(False)
    patch_gdn(model)

    return model, config


def narrow_block(teacher_block, config, q_indices, v_indices, ffn_indices, layer_idx):
    values = config.to_dict()
    values.update(linear_key_head_dim=64, linear_value_head_dim=64, intermediate_size=4096)
    slim_config = Qwen3_5TextConfig(**values)
    slim_config._attn_implementation = "sdpa"

    with torch.device("meta"):
        student = Qwen3_5DecoderLayer(slim_config, layer_idx)

    original = teacher_block.state_dict()
    q = q_indices.to("cuda")
    v = v_indices.to("cuda")
    f = ffn_indices.to("cuda")
    channels = torch.cat((q, q + 2048, v + 4096))
    selected = {}

    for name, value in original.items():
        if name in ("linear_attn.in_proj_qkv.weight", "linear_attn.conv1d.weight"):
            value = value[channels]
        elif name == "linear_attn.in_proj_z.weight":
            value = value[v]
        elif name == "linear_attn.out_proj.weight":
            value = value[:, v]
        elif name == "linear_attn.norm.weight":
            value = value[v[:64]]
        elif name in ("mlp.up_proj.weight", "mlp.gate_proj.weight"):
            value = value[f]
        elif name == "mlp.down_proj.weight":
            value = value[:, f]

        selected[name] = value.detach().clone().float()

    student.load_state_dict(selected, assign=True, strict=True)
    patch_gdn(student)

    return student


def masks_and_rope(model, ids, lengths, offset):
    batch, length = ids.shape
    positions = torch.arange(offset, offset + length, device=ids.device)
    valid = positions[None, :] < lengths[:, None]
    keys = torch.arange(offset + length, device=ids.device)
    causal = (keys[None, :] <= positions[:, None])[None, None, :, :]
    attention = causal & (keys[None, None, None, :] < lengths[:, None, None, None])
    hidden = model.embed_tokens(ids)
    rope = model.rotary_emb(hidden, positions[None, None, :].expand(3, batch, -1))

    return hidden, valid, attention, rope


def block_forward(block, hidden, state, valid, attention=None, rope=None):
    mask = valid if block.block_type == "linear_attention" else attention
    # Earlier Transformers versions accept "cache" in **kwargs but do not use
    # it for native attention. The patched GDN and our decoders always use "cache".
    if block.block_type != "linear_attention" and isinstance(block, Qwen3_5DecoderLayer):
        return block(
            hidden, position_embeddings=rope, attention_mask=mask, **{_ATTENTION_CACHE_ARG: state}
        )
    return block(hidden, position_embeddings=rope, attention_mask=mask, cache=state)


def group_forward(group, hidden, state, valid):
    for block in group:
        hidden = block_forward(block, hidden, state, valid)

    return hidden


def batch_tensors(records, pad_id, device="cuda"):
    lengths = torch.tensor([len(row["ids"]) for row in records], device=device)
    size = int(lengths.max())
    ids = torch.full((len(records), size), pad_id, dtype=torch.long)
    assistant = torch.zeros((len(records), size), dtype=torch.bool)

    for i, row in enumerate(records):
        ids[i, : len(row["ids"])] = torch.tensor(row["ids"])
        assistant[i, : len(row["assistant"])] = torch.tensor(row["assistant"], dtype=torch.bool)

    return ids.to(device), lengths, assistant.to(device)


def make_batches(records, token_budget=32768, max_batch=16, seed=2926):
    import random

    batches, current, total = [], [], 0

    for record in sorted(records, key=lambda row: len(row["ids"])):
        size = len(record["ids"])

        if current and (total + size > token_budget or len(current) >= max_batch):
            batches.append(current)
            current, total = [], 0

        current.append(record)
        total += size

    if current:
        batches.append(current)

    random.Random(seed).shuffle(batches)

    return batches
