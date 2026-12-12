"""BF16 OCC inference with static attention caches and fused recurrent decoding."""

import gc
import json
import math
import types

import torch
import torch.nn.functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule

from occ_distill.evaluation import kv_layout
from occ_distill.models.blocks import load_teacher, block_forward
from occ_distill.runtime.paths import CONFIG_ROOT
from occ_distill.models.inference import load_variant, load_full_network
from occ_distill.models.full_width import FullWidthDecoder
from occ_distill.models.loop_delta import LoopDeltaDecoder
from occ_distill.models.tied_vocab import tied_scores
from occ_distill.evaluation.capture_streams import capture_stream


class InferenceState:
    def __init__(self, model, batch, capacity):
        self.capacity = capacity
        self.column = torch.zeros(1, device="cuda", dtype=torch.long)
        self.left = torch.zeros(batch, device="cuda", dtype=torch.long)
        self.keys = torch.arange(capacity, device="cuda")
        self.recurrent, self.conv, self.kv = {}, {}, {}
        self.offset = 0
        self.decode = False

        for block in model.layers:
            if isinstance(block, LoopDeltaDecoder):
                memory, history = block.allocate_state(batch, "cuda", torch.bfloat16)
                if self.recurrent.keys() & memory.keys():
                    raise ValueError("Loop histories overlap an existing layer")
                self.recurrent.update(memory)
                self.conv.update(history)
            elif isinstance(block, FullWidthDecoder):
                self.recurrent[block.layer_idx], self.conv[block.layer_idx] = block.allocate_state(
                    batch, "cuda", torch.float32
                )
            elif block.block_type == "linear_attention":
                m = block.linear_attn
                i = m.layer_idx
                self.recurrent[i] = torch.zeros(
                    batch,
                    m.num_v_heads,
                    m.head_k_dim,
                    m.head_v_dim,
                    device="cuda",
                    dtype=torch.float32,
                )
                self.conv[i] = torch.zeros(
                    batch, m.conv_dim, m.conv_kernel_size - 1, device="cuda", dtype=torch.bfloat16
                )
            else:
                m = block.self_attn
                shape = (batch, m.config.num_key_value_heads, capacity, m.head_dim)
                self.kv[m.layer_idx] = tuple(
                    torch.zeros(shape, device="cuda", dtype=torch.bfloat16) for _ in range(2)
                )

    def update(self, key, value, layer_idx, **kwargs):
        k, v = self.kv[layer_idx]

        if self.decode:
            k.index_copy_(2, self.column, key)
            v.index_copy_(2, self.column, value)

            return k, v

        end = self.offset + key.shape[2]
        k[:, :, self.offset : end].copy_(key)
        v[:, :, self.offset : end].copy_(value)

        return k[:, :, :end], v[:, :, :end]

    def reset(self, left):
        self.column.zero_()
        self.left.copy_(left)
        self.offset = 0
        self.decode = False

        for value in self.recurrent.values():
            value.zero_()

        for value in self.conv.values():
            value.zero_()

    def memory(self, used):
        def size(x):
            return x.numel() * x.element_size()

        return {
            "recurrent_bytes": sum(map(size, self.recurrent.values())),
            "convolution_bytes": sum(map(size, self.conv.values())),
            "kv_reserved_bytes": sum(size(x) for pair in self.kv.values() for x in pair),
            "kv_used_bytes": sum(size(x) for pair in self.kv.values() for x in pair)
            * used
            // self.capacity,
            "capacity_tokens": self.capacity,
        }


def inference_gdn(self, hidden_states, cache, attention_mask=None, **kwargs):
    if attention_mask is not None:
        hidden_states = hidden_states * attention_mask.unsqueeze(-1).to(hidden_states.dtype)

    batch, length, _ = hidden_states.shape
    raw = self.in_proj_qkv(hidden_states).transpose(1, 2)
    joined = torch.cat((cache.conv[self.layer_idx], raw), dim=-1)

    if length == 1:
        convolved = (
            (joined.float() * self.conv1d.weight[:, 0].float()).sum(-1, keepdim=True).to(raw.dtype)
        )
        mixed = F.silu(convolved).transpose(1, 2)
    else:
        mixed = F.silu(F.conv1d(joined, self.conv1d.weight, groups=self.conv_dim)).transpose(1, 2)

    cache.conv[self.layer_idx].copy_(joined[:, :, -(self.conv_kernel_size - 1) :])

    q, k, v = mixed.split((self.key_dim, self.key_dim, self.value_dim), dim=-1)
    q = q.reshape(batch, length, self.num_k_heads, self.head_k_dim).contiguous()
    k = k.reshape(batch, length, self.num_k_heads, self.head_k_dim).contiguous()
    v = v.reshape(batch, length, self.num_v_heads, self.head_v_dim).contiguous()
    beta = self.in_proj_b(hidden_states).sigmoid()
    a = self.in_proj_a(hidden_states)
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
    operation = fused_recurrent_gated_delta_rule if length == 1 else chunk_gated_delta_rule
    out, state = operation(
        q=q,
        k=k,
        v=v,
        g=g.contiguous(),
        beta=beta.contiguous(),
        initial_state=cache.recurrent[self.layer_idx],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    cache.recurrent[self.layer_idx].copy_(state)
    z = self.in_proj_z(hidden_states).reshape(-1, self.head_v_dim)
    features = self.norm(out.reshape(-1, self.head_v_dim), z).reshape(batch, length, self.value_dim)

    return self.out_proj(features)


def drop_group(model, group):
    """Delete one three-block GDN group while preserving original cache layer indices."""
    if group not in range(8):
        raise ValueError(f"Unknown Gated DeltaNet group: {group}")
    start = 4 * group
    blocks = model.layers[start : start + 3]
    if len(blocks) != 3 or any(block.block_type != "linear_attention" for block in blocks):
        raise ValueError(f"Group {group} does not contain three Gated DeltaNet layers")
    model.layers = torch.nn.ModuleList([*model.layers[:start], *model.layers[start + 3 :]])


class Engine:
    def __init__(
        self,
        root,
        group=None,
        checkpoint=None,
        *,
        remove_group=False,
        active_groups=None,
        wrr_extra_reads=None,
        wrr_prefill_chunk=None,
        compact_loop=None,
        cache_quantum=2048,
        prefill_layout="standard",
    ):
        if prefill_layout not in kv_layout.LAYOUTS or cache_quantum not in kv_layout.QUANTA:
            raise ValueError("Unsupported cache layout")
        self.prefill_layout = prefill_layout
        self.cache_quantum = cache_quantum
        protocol = json.loads((CONFIG_ROOT / "training.json").read_text(encoding="utf-8"))
        self.prefill_tokens = protocol.get("execution", {}).get("evaluation_prefill_tokens", 2048)
        if compact_loop and group != "Full":
            raise ValueError("Compact loading is only valid for a full Loop model")
        if group == "Full":
            self.model = load_full_network(
                root, checkpoint, active_groups=active_groups, compact_loop=compact_loop
            )
        elif group is None or remove_group:
            self.model = load_teacher(root)[0]
            if group is not None:
                drop_group(self.model, group)
        else:
            self.model = load_variant(checkpoint, group)
        if group is not None and (wrr_extra_reads is not None or wrr_prefill_chunk is not None):
            blocks = [
                block
                for block in self.model.layers
                if isinstance(block, FullWidthDecoder) and block.schedule == "WRR"
            ]
            if not blocks:
                raise ValueError("WRR inference options require a WRR replacement")
            if wrr_prefill_chunk not in (None, 64, 128, 256):
                raise ValueError("WRR prefill chunks must have 64, 128, or 256 tokens")
            for block in blocks:
                if wrr_extra_reads is not None:
                    block.set_wrr_depth(wrr_extra_reads)
                block.wrr_prefill_chunk = wrr_prefill_chunk
        rotary = {name: value.clone() for name, value in self.model.rotary_emb.named_buffers()}
        addresses = [
            (block.address, dict(block.address.named_buffers()))
            for block in self.model.layers
            if isinstance(block, FullWidthDecoder)
        ]
        self.model.to(dtype=torch.bfloat16).eval().requires_grad_(False)
        for address, buffers in addresses:
            for name, value in buffers.items():
                setattr(address, name, value)

        for name, value in rotary.items():
            setattr(self.model.rotary_emb, name, value)

        for block in self.model.layers:
            if block.block_type == "linear_attention" and not isinstance(
                block, (FullWidthDecoder, LoopDeltaDecoder)
            ):
                block.linear_attn.forward = types.MethodType(inference_gdn, block.linear_attn)

        if self.prefill_layout != "standard":
            kv_layout.install(self.model, batched=self.prefill_layout == "batched")
        self.state = None
        self.graph = None
        self.shape = None

    def release_batch(self):
        if self.graph is not None:
            torch.cuda.synchronize()
            self.graph.reset()
        self.graph = self.state = self.shape = None
        self.step_logits = self.step_ids = None

    def close(self):
        """Release graph, history, and model even if a harness keeps this engine alive."""
        self.release_batch()
        self.model = None
        gc.collect()
        torch.cuda.empty_cache()

    def allocate(self, batch, capacity):
        shape = (batch, capacity)

        if shape != self.shape:
            self.release_batch()
            gc.collect()
            torch.cuda.empty_cache()
            self.state = InferenceState(self.model, batch, capacity)
            self.shape = shape
            self.step_ids = torch.zeros(batch, 1, device="cuda", dtype=torch.long)

    @torch.inference_mode()
    def forward(self, ids, offset, decode=False, all_hidden=False, *, implicit=False):
        state = self.state
        batch, length = ids.shape
        state.decode = decode
        state.offset = offset
        positions = state.column if decode else torch.arange(offset, offset + length, device="cuda")
        valid = positions[None, :] >= state.left[:, None]
        rotary_positions = (positions[None, :] - state.left[:, None]).clamp_min(0)
        end = state.capacity if decode else offset + length
        keys = state.keys[:end]
        if implicit:
            if decode or self.prefill_layout != "aligned" or length < 2:
                raise ValueError("Implicit causal alignment is prefill only")
            mask = None
        else:
            mask = (keys[None, None, :] <= positions[None, :, None]) & (
                keys[None, None, :] >= state.left[:, None, None]
            )
            mask = mask[:, None]
        hidden = self.model.embed_tokens(ids)
        rope = self.model.rotary_emb(hidden, rotary_positions[None].expand(3, -1, -1))

        for block in self.model.layers:
            hidden = block_forward(block, hidden, state, valid, mask, rope)

        hidden = self.model.norm(hidden)

        if all_hidden:
            return hidden

        return tied_scores(self.model.embed_tokens, hidden[:, -1])

    @torch.inference_mode()
    def prefill(self, prompts, max_new, pad_id, chunk=None):
        chunk = self.prefill_tokens if chunk is None else chunk
        lengths = [len(x) for x in prompts]
        width = max(lengths)
        capacity = kv_layout.capacity(width, max_new, self.cache_quantum)
        aligned = kv_layout.can_align(self.prefill_layout, lengths)
        self.allocate(len(prompts), capacity)
        left = torch.tensor([width - n for n in lengths], device="cuda")
        self.state.reset(left)
        ids = torch.full((len(prompts), width), pad_id, device="cuda", dtype=torch.long)

        for i, prompt in enumerate(prompts):
            ids[i, width - len(prompt) :] = torch.tensor(prompt, device="cuda")

        for offset in range(0, width, chunk):
            part = ids[:, offset : offset + chunk]
            logits = self.forward(part, offset, implicit=aligned and part.shape[1] > 1)

        self.state.column.fill_(width)

        return logits

    @torch.inference_mode()
    def capture(self):
        if self.graph is not None:
            return

        recurrent = {i: x.clone() for i, x in self.state.recurrent.items()}
        conv = {i: x.clone() for i, x in self.state.conv.items()}
        column = self.state.column.clone()
        self.step_ids.zero_()
        stream = capture_stream()
        stream.wait_stream(torch.cuda.current_stream())

        with torch.cuda.stream(stream):
            for _ in range(3):
                self.step_logits = self.forward(self.step_ids, 0, decode=True)

        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()

        with torch.cuda.graph(self.graph, stream=stream):
            self.step_logits = self.forward(self.step_ids, 0, decode=True)

        for i, x in recurrent.items():
            self.state.recurrent[i].copy_(x)

        for i, x in conv.items():
            self.state.conv[i].copy_(x)

        self.state.column.copy_(column)

    @torch.inference_mode()
    def step(self, ids, graph=True):
        if graph:
            self.step_ids.copy_(ids)
            self.graph.replay()
            result = self.step_logits
        else:
            result = self.forward(ids, 0, decode=True)

        self.state.column.add_(1)

        return result

    @torch.inference_mode()
    def generate(
        self,
        prompts,
        max_new,
        pad_id,
        eos_ids,
        graph=True,
        *,
        temperature=None,
        generator=None,
        return_logprobs=False,
    ):
        if temperature is not None and (not math.isfinite(temperature) or temperature <= 0):
            raise ValueError("Sampling requires a finite positive temperature")
        logits = self.prefill(prompts, max_new, pad_id)

        if graph:
            self.capture()

        outputs = [[] for _ in prompts]
        logprobs = [[] for _ in prompts] if return_logprobs else None
        finished = [False] * len(prompts)

        for step in range(max_new):
            if temperature is None:
                tokens = logits.argmax(-1)
            else:
                distribution = (logits.float() / temperature).log_softmax(-1)
                tokens = torch.multinomial(distribution.exp(), 1, generator=generator).squeeze(-1)

            if logprobs is not None:
                if temperature is None:
                    distribution = logits.float().log_softmax(-1)
                selected = distribution.gather(-1, tokens[:, None]).squeeze(-1).tolist()
            for i, token in enumerate(tokens.tolist()):
                if not finished[i]:
                    outputs[i].append(token)
                    if logprobs is not None:
                        logprobs[i].append(selected[i])
                    finished[i] = token in eos_ids

            if all(finished) or step + 1 == max_new:
                break

            logits = self.step(tokens[:, None], graph=graph)

        return (outputs, logprobs) if return_logprobs else outputs

    @torch.inference_mode()
    def score_completions(self, prompts, completions, pad_id, *, temperature):
        """Replay generated continuations with eager decode and no sampling."""
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Scoring requires a finite positive temperature")
        if not completions or len(prompts) != len(completions) or not all(completions):
            raise ValueError("Each prompt needs a nonempty completion")
        count = max(map(len, completions))
        logits = self.prefill(prompts, count, pad_id)
        output = [[] for _ in prompts]
        for position in range(count):
            tokens = torch.tensor(
                [
                    sequence[position] if position < len(sequence) else pad_id
                    for sequence in completions
                ],
                dtype=torch.long,
                device=logits.device,
            )[:, None]
            distribution = (logits.float() / temperature).log_softmax(-1)
            scores = distribution.gather(-1, tokens).squeeze(-1).tolist()
            for row, score in enumerate(scores):
                if position < len(completions[row]):
                    output[row].append(score)
            if position + 1 < count:
                logits = self.step(tokens, graph=False)
        return output
