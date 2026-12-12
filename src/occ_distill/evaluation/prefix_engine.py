"""Opt-in compressed prefix engine for separate memory and output audits."""

import gc

import torch

from occ_distill.evaluation import prefix_attention
from occ_distill.evaluation.engine import Engine, InferenceState
from occ_distill.evaluation.kv_prefix import Prefix, PrefixArena, plan


class PrefixState(InferenceState):
    def __init__(self, model, batch, capacity, prompt, tile, backend, *, fixed_workspace=False):
        # Preserve the native convolution and recurrent layouts without ever
        # materializing a full-size alternate BF16 KV cache.
        super().__init__(model, batch, 1)
        self.capacity = capacity
        self.keys = torch.arange(capacity, device="cuda")
        self.layers = {}
        self.arena = PrefixArena() if fixed_workspace else None
        for layer in model.layers:
            if layer.block_type != "full_attention":
                continue
            attn = layer.self_attn
            i = attn.layer_idx
            b, h, _, d = self.kv.pop(i)[0].shape
            slot = Prefix(b, h, capacity, d, prompt, tile, "cuda")
            prefix_attention.attach(attn, slot, backend)
            self.layers[i] = slot
        if self.kv or not self.layers:
            raise ValueError("Unexpected attention layout")

    def update(self, key, value, layer_idx, **kwargs):
        slot = self.layers[layer_idx]
        if self.decode:
            return slot.append(key, value, self.column)
        return slot.prefill(key, value, self.offset, self.left, arena=self.arena)

    def reset(self, left):
        super().reset(left)
        for layer in self.layers.values():
            layer.reset()

    def memory(self, used):
        report = super().memory(used)
        report.update(
            kv_reserved_bytes=sum(x.bytes(self.capacity) for x in self.layers.values()),
            kv_used_bytes=sum(x.bytes(used) for x in self.layers.values()),
            kv_prefix_tokens=next(iter(self.layers.values())).end,
        )
        if self.arena is not None:
            report.update(
                workspace_peak_bytes=self.arena.peak, workspace_live_bytes=self.arena.live
            )
        return report


class PrefixEngine(Engine):
    """Compress only completed full prompt tiles. Direct scoring retains native KV."""

    def __init__(
        self, root, *, checkpoint, backend="reference", teacher=False, fixed_workspace=False
    ):
        if type(fixed_workspace) is not bool:
            raise ValueError("Invalid scratch selection")
        self.fixed_workspace = fixed_workspace
        if backend not in ("reference", "fused"):
            raise ValueError("Invalid attention backend")
        if teacher != (checkpoint is None):
            raise ValueError("Only a teacher uses the original weights")
        if teacher:
            super().__init__(root, cache_quantum=128)
        else:
            super().__init__(root, group="Full", checkpoint=checkpoint, cache_quantum=128)
        self._request = None
        self.backend = backend
        prefix_attention.install(self.model)

    def allocate(self, batch, capacity):
        if self._request is None:
            return super().allocate(batch, capacity)
        width, tile = self._request
        size = plan(width, capacity, tile)
        if not size:
            return super().allocate(batch, capacity)
        identity = (batch, capacity, width, tile, self.backend, self.fixed_workspace)
        if self.shape != identity:
            self.release_batch()
            gc.collect()
            torch.cuda.empty_cache()
            self.state = PrefixState(
                self.model,
                batch,
                capacity,
                width,
                tile,
                self.backend,
                fixed_workspace=self.fixed_workspace,
            )
            self.step_ids = torch.zeros(batch, 1, device="cuda", dtype=torch.long)
            self.shape = identity

    @torch.inference_mode()
    def prefill(self, prompts, max_new, pad_id, chunk=None):
        tile = self.prefill_tokens if chunk is None else chunk
        if not prompts or min(map(len, prompts)) == 0 or type(max_new) is not int or max_new <= 0:
            raise ValueError("A nonempty prompt and positive decode budget are required")
        self._request = (max(map(len, prompts)), tile)
        try:
            return super().prefill(prompts, max_new, pad_id, chunk=tile)
        finally:
            self._request = None
            if isinstance(self.state, PrefixState) and self.state.arena is not None:
                self.state.arena.release()
