"""Full-width multihead adaptations of the single-block variants in main."""

import copy
import math

from occ.models.gated_delta import VARIANTS, Address, rms, normalize

import torch
import torch.nn.functional as F
from torch import nn

VARIANT_NAMES = tuple(name for name in VARIANTS if not name.startswith("stack3"))
ARCHITECTURE_ID = "gdn-3to1-full-width-v1"


def selected_variant(metadata):
    if metadata == {"architecture": "tri3-full-width-v1"}:
        return "tri3"
    if metadata.get("architecture") == ARCHITECTURE_ID:
        variant = metadata["variant"]
        if variant not in VARIANT_NAMES:
            raise ValueError(f"Unknown single-block variant: {variant}")
        return variant
    return None


def delta_writes(key, value, log_decay, beta, memory, heads_per_key=1):
    """Solve one chunk's causal writes. Reads can reuse the solution."""
    decay = log_decay.cumsum(-1)
    rate = beta[..., None]
    survival = (decay[..., :, None] - decay[..., None, :]).tril().exp().tril()
    shared_key = key[..., ::heads_per_key, :, :]
    gram = shared_key @ shared_key.transpose(-2, -1)
    if heads_per_key > 1:
        gram = gram.repeat_interleave(heads_per_key, dim=-3)
    coefficients = (gram * survival * rate).tril(-1)
    initial_decay = decay.exp()[..., None]
    residual = rate * (value - (key @ memory) * initial_decay)
    writes = torch.linalg.solve_triangular(coefficients, residual, upper=False, unitriangular=True)
    if torch.is_inference_mode_enabled():
        final = memory * initial_decay[..., -1:, :]
        flat = final.flatten(0, -3)
        torch.baddbmm(
            flat,
            key.transpose(-2, -1).flatten(0, -3),
            (writes * survival[..., -1, :, None]).flatten(0, -3),
            out=flat,
        )
    else:
        final = memory * initial_decay[..., -1:, :] + key.transpose(-2, -1) @ (
            writes * survival[..., -1, :, None]
        )
    return initial_decay, survival, writes, final


def delta_read(query, key, memory, initial_decay, survival, writes):
    initial = (query @ memory) * initial_decay
    return initial + ((query @ key.transpose(-2, -1)) * survival) @ writes


def delta_scan(q, k, v, log_decay, beta, memory, chunk_size=64, heads_per_key=1):
    """Solve the causal delta updates within each chunk, keeping FP32 state."""
    outputs = []
    with torch.autocast(q.device.type, enabled=False):
        for start in range(0, q.size(-2), chunk_size):
            stop = start + chunk_size
            query, key, value = (x[..., start:stop, :].float() for x in (q, k, v))
            initial_decay, survival, writes, final = delta_writes(
                key,
                value,
                log_decay[..., start:stop].float(),
                beta[..., start:stop].float(),
                memory,
                heads_per_key,
            )
            outputs.append(delta_read(query, key, memory, initial_decay, survival, writes))
            memory = final
    return torch.cat(outputs, dim=-2), memory


class FullWidthDecoder(nn.Module):
    block_type = "linear_attention"

    def __init__(self, source, variant):
        super().__init__()
        if variant not in VARIANT_NAMES:
            raise ValueError(f"Unknown single-block variant: {variant}")
        native = source.linear_attn
        self.layer_idx = native.layer_idx
        self.num_k_heads = native.num_k_heads
        self.num_v_heads = native.num_v_heads
        self.head_k_dim = native.head_k_dim
        self.head_v_dim = native.head_v_dim
        self.key_size = self.num_k_heads * self.head_k_dim
        self.value_size = self.num_v_heads * self.head_v_dim
        kind, role, reduction, self.schedule = VARIANTS[variant]
        self.convolution = kind.startswith("conv")
        self.training_chunk_tokens = {"W": 2048, "WRR": 256}.get(self.schedule, 16)
        self.wrr_extra_reads = 2
        self.wrr_halt_rms = None
        self.wrr_prefill_chunk = None
        self.wrr_loop_ffn = False
        self.sparse = kind.endswith("sparse")
        bank_side = max(4, math.ceil(math.sqrt((self.head_k_dim + reduction) / role)))
        grid = (3, 4) if bank_side == 4 else (bank_side, bank_side)
        rows = (math.prod(grid) if self.sparse else self.head_k_dim) * role - reduction
        self.address = Address(self.head_k_dim, role, rows, self.sparse, grid)
        self.qkv = copy.deepcopy(native.in_proj_qkv)
        self.output_gate = copy.deepcopy(native.in_proj_z)
        self.decay = copy.deepcopy(native.in_proj_a)
        self.write_gate = copy.deepcopy(native.in_proj_b)
        self.output = copy.deepcopy(native.out_proj)
        self.input_layernorm = copy.deepcopy(source.input_layernorm)
        self.post_attention_layernorm = copy.deepcopy(source.post_attention_layernorm)
        self.mlp = copy.deepcopy(source.mlp)
        weight = native.in_proj_a.weight
        self.retention = nn.Parameter(
            weight.new_tensor([0.0, -3.0] if self.convolution else [5.0, 0.4])
        )
        if self.convolution:
            current = weight.new_ones(2 * self.key_size + self.value_size)
            current[self.key_size : 2 * self.key_size] = 0
            self.taps = nn.Parameter(torch.stack((current, 1 - current), dim=-1))
            self.gain = nn.Parameter(weight.new_ones(self.num_v_heads, self.head_v_dim))
        self.to(device=weight.device, dtype=torch.float32).requires_grad_(True)

    def allocate_state(self, batch, device, dtype):
        memory = torch.zeros(
            batch,
            self.num_v_heads,
            self.address.rows,
            self.head_v_dim,
            device=device,
            dtype=torch.float32,
        )
        history_shape = (
            (batch, 1, 2 * self.key_size + self.value_size)
            if self.convolution
            else (batch, self.schedule.count("W"), self.num_k_heads, self.head_k_dim)
        )
        return memory, torch.zeros(history_shape, device=device, dtype=dtype)

    def address_heads(self, x, delayed=False):
        if self.sparse:
            with torch.autocast(x.device.type, enabled=False):
                x_address = self.address(x.float())
            if delayed:
                x_address = x_address * x.ne(0).any(-1, keepdim=True)
        else:
            x_address = self.address(x)
        return x_address.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=-2)

    def split(self, raw):
        q, k, v = raw.split((self.key_size, self.key_size, self.value_size), dim=-1)
        shape = (self.num_k_heads, self.head_k_dim)
        return (
            normalize(q.float().unflatten(-1, shape), 1e-6),
            normalize(k.float().unflatten(-1, shape), 1e-6),
            v.unflatten(-1, (self.num_v_heads, self.head_v_dim)),
        )

    def gates(self, x):
        a = self.decay(x).float()
        b = self.write_gate(x).float()
        if self.convolution:
            return -self.retention[0].float().exp() * F.softplus(
                a + self.retention[1].float()
            ), b.sigmoid()
        return F.logsigmoid(a + self.retention[0].float()), (
            b + self.retention[1].float()
        ).sigmoid()

    def residual(self, hidden, x, read):
        gate = self.output_gate(x).unflatten(-1, (self.num_v_heads, self.head_v_dim))
        if self.convolution:
            signal = F.silu(gate) * self.gain * rms(read)
        else:
            signal = gate.sigmoid() * rms(read, 1e-3)
        return hidden + self.output(signal.flatten(-2).to(gate.dtype))

    @staticmethod
    def lag_current(x, history, valid):
        shape = (x.shape[0], x.shape[1], *([1] * (x.ndim - 2)))
        tokens = torch.arange(1, x.shape[1] + 1, device=x.device) * valid
        previous = F.pad(tokens.cummax(1).values[:, :-1], (1, 0))
        joined = torch.cat((history, x), dim=1)
        last = tokens.amax(1, keepdim=True)
        delayed = joined.gather(1, previous.reshape(shape).expand_as(x))
        last_shape = (x.shape[0], 1, *([1] * (x.ndim - 2)))
        carry = joined.gather(1, last.reshape(last_shape).expand_as(history))
        return delayed, carry

    def single_write(self, hidden, memory, history, valid):
        x = self.input_layernorm(hidden)
        raw = self.qkv(x)
        if self.convolution:
            previous, history = self.lag_current(raw.float(), history.float(), valid)
            raw = F.silu(raw.float() * self.taps[:, 0] + previous * self.taps[:, 1])
        q, k, v = self.split(raw)
        if not self.convolution:
            k, history = self.lag_current(k, history.float(), valid)
        query = self.address_heads(q).transpose(1, 2)
        key = self.address_heads(k, delayed=not self.convolution).transpose(1, 2)
        log_decay, beta = self.gates(x)
        log_decay = (log_decay * valid[..., None]).transpose(1, 2)
        beta = (beta * valid[..., None]).transpose(1, 2)
        value = v.transpose(1, 2)
        if hidden.shape[1] == 1:
            address = key.squeeze(-2).unsqueeze(-1)
            memory = memory * log_decay.exp().unsqueeze(-1)
            error = value.squeeze(-2).float() - (address * memory).sum(-2)
            memory = memory + address * (beta * error).unsqueeze(-2)
            read = (memory * query.squeeze(-2).unsqueeze(-1)).sum(-2).unsqueeze(-2)
        else:
            read, memory = delta_scan(
                query,
                key,
                value,
                log_decay,
                beta,
                memory,
                heads_per_key=self.num_v_heads // self.num_k_heads,
            )
        return self.residual(hidden, x, read.transpose(1, 2)), memory, history

    def set_wrr_loop_ffn(self, enabled):
        if enabled and self.schedule != "WRR":
            raise ValueError("Shared in-loop FFN requires WRR")
        self.wrr_loop_ffn = enabled

    def wrr_residual(self, hidden, x, read):
        hidden = self.residual(hidden, x, read)
        if self.wrr_loop_ffn:
            hidden = hidden + self.mlp(self.post_attention_layernorm(hidden)) / 3
        return hidden

    def set_wrr_depth(self, extra_reads=2, *, halt_rms=None):
        """Keep at least one recurrent read and optionally halt eager token decode."""
        if self.schedule != "WRR" or type(extra_reads) is not int or extra_reads not in (1, 2):
            raise ValueError("WRR requires one or two additional reads")
        if halt_rms is not None and (
            extra_reads != 2 or not math.isfinite(halt_rms) or halt_rms < 0
        ):
            raise ValueError("Adaptive decode needs two available reads and a finite threshold")
        self.wrr_extra_reads = extra_reads
        self.wrr_halt_rms = halt_rms

    def write_read_read(self, hidden, memory, history, valid):
        outputs = []
        for tokens, keep in zip(hidden.split(64, dim=1), valid.split(64, dim=1), strict=True):
            x = self.input_layernorm(tokens)
            q, k, v = self.split(self.qkv(x))
            delayed, history = self.lag_current(k, history.float(), keep)
            key = self.address_heads(delayed).transpose(1, 2)
            decay, beta = self.gates(x)

            with torch.autocast(hidden.device.type, enabled=False):
                initial_decay, survival, writes, final = delta_writes(
                    key,
                    v.transpose(1, 2).float(),
                    (decay * keep[..., None]).transpose(1, 2),
                    (beta * keep[..., None]).transpose(1, 2),
                    memory,
                )

            for action in range(1 + self.wrr_extra_reads):
                if action:
                    x = self.input_layernorm(tokens)
                    query_raw = F.linear(
                        x,
                        self.qkv.weight[: self.key_size],
                        None if self.qkv.bias is None else self.qkv.bias[: self.key_size],
                    )
                    q = normalize(
                        query_raw.float().unflatten(-1, (self.num_k_heads, self.head_k_dim)), 1e-6
                    )
                query = self.address_heads(q).transpose(1, 2)
                with torch.autocast(hidden.device.type, enabled=False):
                    read = delta_read(query, key, memory, initial_decay, survival, writes)
                tokens = self.wrr_residual(tokens, x, read.transpose(1, 2))

            outputs.append(tokens)
            memory = final
        return torch.cat(outputs, dim=1), memory, history

    @staticmethod
    def wrr_state_read(memory, query):
        if torch.is_inference_mode_enabled():
            with torch.autocast(memory.device.type, enabled=False):
                return (memory.transpose(-1, -2) @ query).squeeze(-1)
        return (memory * query).sum(-2)

    def wrr_decode(self, hidden, memory, history, valid):
        token = hidden[:, 0]
        keep = valid[:, 0]
        x = self.input_layernorm(token)
        q, k, v = self.split(self.qkv(x))
        address = self.address_heads(history[:, 0]).unsqueeze(-1)
        decay, beta = self.gates(x)
        decay = torch.where(keep[:, None], decay, 0.0).exp()
        memory = memory * decay[..., None, None]
        error = v.float() - self.wrr_state_read(memory, address)
        update = ((beta * keep[:, None])[..., None] * error).unsqueeze(-2)
        if torch.is_inference_mode_enabled():
            memory.addcmul_(address, update)
        else:
            memory = memory + address * update
        query = self.address_heads(q).unsqueeze(-1)
        token = self.wrr_residual(token, x, self.wrr_state_read(memory, query))
        halt = self.wrr_halt_rms
        can_halt = (
            halt is not None
            and torch.is_inference_mode_enabled()
            and (not token.is_cuda or not torch.cuda.is_current_stream_capturing())
        )
        for read in range(self.wrr_extra_reads):
            previous = token
            x = self.input_layernorm(token)
            raw = F.linear(
                x,
                self.qkv.weight[: self.key_size],
                None if self.qkv.bias is None else self.qkv.bias[: self.key_size],
            )
            q = normalize(raw.float().unflatten(-1, (self.num_k_heads, self.head_k_dim)), 1e-6)
            query = self.address_heads(q).unsqueeze(-1)
            token = self.wrr_residual(token, x, self.wrr_state_read(memory, query))
            if can_halt and read == 0:
                baseline = previous.float().square().mean(-1).clamp_min(1e-8)
                change = (token.float() - previous.float()).square().mean(-1)
                if bool(((change <= baseline * halt**2) | ~keep).all()):
                    break
        history = torch.where(keep[:, None, None, None], k[:, None], history)
        return token[:, None], memory, history

    def multiple_actions(self, hidden, memory, history, valid):
        outputs = []
        for token, keep in zip(hidden.unbind(1), valid.unbind(1), strict=True):
            keys = []
            for action in self.schedule:
                x = self.input_layernorm(token)
                q, k, v = self.split(self.qkv(x))
                if action == "W":
                    address = self.address_heads(history[:, len(keys)]).unsqueeze(-1)
                    keys.append(k)
                    decay, beta = self.gates(x)
                    decay = torch.where(keep[:, None], decay, 0.0).exp()
                    beta = beta * keep[:, None]
                    memory = memory * decay[..., None, None]
                    error = v.float() - (memory * address).sum(-2)
                    memory = memory + address * (beta[..., None] * error).unsqueeze(-2)
                query = self.address_heads(q).unsqueeze(-1)
                token = self.wrr_residual(token, x, (memory * query).sum(-2))
            history = torch.where(keep[:, None, None, None], torch.stack(keys, dim=1), history)
            outputs.append(token)
        return torch.stack(outputs, dim=1), memory, history

    def forward(self, hidden, position_embeddings=None, attention_mask=None, cache=None):
        idx = self.layer_idx
        static = cache is not None and hasattr(cache, "decode")
        if cache is not None and idx in cache.recurrent:
            memory, history = cache.recurrent[idx], cache.conv[idx]
        else:
            memory, history = self.allocate_state(hidden.shape[0], hidden.device, torch.float32)

        valid = attention_mask
        if valid is None:
            valid = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)

        if self.schedule == "W":
            sequence = self.single_write
        elif self.schedule == "WRR":
            sequence = self.wrr_decode if hidden.shape[1] == 1 else self.write_read_read
        else:
            sequence = self.multiple_actions
        prefill_chunk = self.wrr_prefill_chunk
        tiled = (
            self.schedule == "WRR"
            and torch.is_inference_mode_enabled()
            and prefill_chunk is not None
            and hidden.shape[1] > prefill_chunk
        )
        if tiled:
            output = torch.empty_like(hidden)
            for offset in range(0, hidden.shape[1], prefill_chunk):
                end = offset + prefill_chunk
                part, memory, history = sequence(
                    hidden[:, offset:end], memory, history, valid[:, offset:end]
                )
                if not self.wrr_loop_ffn:
                    part.add_(self.mlp(self.post_attention_layernorm(part)))
                output[:, offset:end].copy_(part)
            hidden = output
        else:
            hidden, memory, history = sequence(hidden, memory, history, valid)
        if static:
            cache.recurrent[idx].copy_(memory)
            cache.conv[idx].copy_(history)
        elif cache is not None:
            cache.recurrent[idx] = memory
            cache.conv[idx] = history
        if tiled or self.wrr_loop_ffn:
            return hidden
        if self.schedule == "WRR" and torch.is_inference_mode_enabled():
            for chunk in hidden.split(self.training_chunk_tokens, dim=1):
                chunk.add_(self.mlp(self.post_attention_layernorm(chunk)))
            return hidden
        return hidden + self.mlp(self.post_attention_layernorm(hidden))
