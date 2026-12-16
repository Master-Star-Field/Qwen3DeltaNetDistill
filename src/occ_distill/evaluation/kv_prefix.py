"""Asymmetric INT8 for closed attention-prefix tiles, never for recurrent history.

Complete prompt tiles may be packed once. Current input and the whole response
remain BF16. Never share scales with future keys being scored in the same call.
"""

from dataclasses import dataclass

import torch

GROUP = 64


def plan(prompt, capacity, tile):
    if any(type(x) is not int or x <= 0 for x in (prompt, capacity, tile)):
        raise ValueError("Invalid attention shape")
    if capacity < prompt or tile % GROUP:
        raise ValueError("Invalid prefix plan")
    return prompt // GROUP * GROUP


def _check(k, v):
    if (
        k.ndim != 4
        or k.shape != v.shape
        or not k.numel()
        or k.dtype != torch.bfloat16
        or v.dtype != k.dtype
        or k.device != v.device
        or k.shape[-1] % GROUP
        or k.shape[-2] % GROUP
    ):
        raise ValueError("Expected matched, complete BF16 tiles")


def quantize(x, dim):
    scale = (x.float().abs().amax(dim=dim, keepdim=True) / 127).clamp_min(1.0e-30).bfloat16()
    codes = (x.float() / scale.float()).round().clamp(-127, 127).to(torch.int8)
    return codes, scale.squeeze(dim)


@dataclass
class Packed:
    keys: torch.Tensor
    values: torch.Tensor
    key_step: torch.Tensor
    value_step: torch.Tensor

    def bytes(self, length=None):
        n = self.keys.shape[2] if length is None else length
        if n < 0 or n > self.keys.shape[2] or n % GROUP:
            raise ValueError("Only account for complete tiles")
        b, h, _, d = self.keys.shape
        return 2 * b * h * d * n + 4 * b * h * d * (n // GROUP)

    def decode(self, start, end):
        b, h, t, d = self.keys.shape
        if start % GROUP or end % GROUP or start < 0 or end > t or start >= end:
            raise ValueError("Cannot expand incomplete tiles")
        n = end - start
        k = self.keys[:, :, start:end].reshape(b, h, n // GROUP, GROUP, d)
        v = self.values[:, :, start:end].reshape(b, h, n, d // GROUP, GROUP)
        a = self.key_step[:, :, start // GROUP : end // GROUP].unsqueeze(-2)
        c = self.value_step[:, :, start:end].unsqueeze(-1)
        return tuple(
            (x.float() * w.float()).bfloat16().view(b, h, n, d) for x, w in [(k, a), (v, c)]
        )

    def decode_into(self, n, dst, *, direct=True):
        """Expand only the preceding complete tiles straight into the SDPA work buffers.

        A signed INT8 code is represented exactly by BF16. Multiplying it by
        one BF16 scale needs at most one final rounding. No decoded floats
        are stored across layers, and the trailing live tile is never touched.
        """
        b, h, cap, d = self.keys.shape
        if (
            type(n) is not int
            or n <= 0
            or n > cap
            or n % GROUP
            or len(dst) != 2
            or dst[0].shape != dst[1].shape
            or dst[0].data_ptr() == dst[1].data_ptr()
            or any(
                x.ndim != 4
                or x.shape[:2] != (b, h)
                or x.shape[2] < n
                or x.shape[3] != d
                or x.device != self.keys.device
                or x.dtype != torch.bfloat16
                or not x.is_contiguous()
                for x in dst
            )
        ):
            raise ValueError("Invalid closed prefix output buffer")
        for out, codes, scales, shape in (
            (
                dst[0],
                self.keys,
                self.key_step[:, :, : n // GROUP].unsqueeze(-2),
                (b, h, n // GROUP, GROUP, d),
            ),
            (
                dst[1],
                self.values,
                self.value_step[:, :, :n].unsqueeze(-1),
                (b, h, n, d // GROUP, GROUP),
            ),
        ):
            view = out[:, :, :n].view(shape)
            code = codes[:, :, :n].view(shape)
            if direct:
                torch.mul(code, scales, out=view)
            else:
                view.copy_(code).mul_(scales)

    def store(self, p, start):
        end = start + p.keys.shape[2]
        if start % GROUP or start < 0 or end > self.keys.shape[2]:
            raise ValueError("Cannot store a partial tile")
        target = (
            self.keys[:, :, start:end],
            self.values[:, :, start:end],
            self.key_step[:, :, start // GROUP : end // GROUP],
            self.value_step[:, :, start:end],
        )
        for a, b in zip(target, (p.keys, p.values, p.key_step, p.value_step), strict=True):
            if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
                raise ValueError("Incompatible prefix tiles")
            a.copy_(b)


def pack(k, v):
    _check(k, v)
    b, h, n, d = k.shape
    keys, ks = quantize(k.reshape(b, h, n // GROUP, GROUP, d), -2)
    values, vs = quantize(v.reshape(b, h, n, d // GROUP, GROUP), -1)
    return Packed(keys.reshape_as(k), values.reshape_as(v), ks, vs)


class PrefixArena:
    """One same-stream BF16 scratch pair shared by the sequential attention calls.

    The caller consumes the returned prefix before the next request for a view.
    It must not be a persistent cache. The engine drops storage before capture.
    """

    def __init__(self):
        self._data = None
        self._layout = None
        self._stream = None
        self.peak = 0

    def history(self, k, v, prompt, end):
        if (
            k.ndim != 4
            or k.shape != v.shape
            or k.dtype != torch.bfloat16
            or k.device != v.device
            or v.dtype != k.dtype
            or type(prompt) is not int
            or type(end) is not int
            or not k.numel()
            or not k.size(2) < end <= prompt
        ):
            raise ValueError("Invalid live prefix tile")
        b, h, _, d = k.shape
        layout = (b, h, d, prompt, k.device)
        stream = torch.cuda.current_stream(k.device) if k.is_cuda else None
        if self._data is None:
            self._data = k.new_empty((2, b * h * d * prompt))
            self._layout = layout
            self._stream = stream
            self.peak = self._data.numel() * self._data.element_size()
        elif self._layout != layout or self._stream != stream:
            raise ValueError("Changing scratch layout or stream during a prefill")
        if any(x.untyped_storage().data_ptr() == self._data.data_ptr() for x in (k, v)):
            raise ValueError("Input must not alias prefix scratch")
        return tuple(self._data[i, : b * h * end * d].view(b, h, end, d) for i in range(2))

    def release(self):
        self._data = self._layout = self._stream = None

    @property
    def live(self):
        return 0 if self._data is None else self.peak


class Prefix:
    """One attention layer, with bounded temporary memory during prefill."""

    def __init__(self, b, h, t, d, prompt, tile, device):
        n = plan(prompt, t, tile)
        if min(b, h, d) <= 0 or d % GROUP:
            raise ValueError("Incompatible attention shape")
        self.prompt = prompt
        self.end = n
        self.tile = tile
        self.cursor = 0
        self.capacity = t
        self.packed = Packed(
            torch.empty((b, h, n, d), dtype=torch.int8, device=device),
            torch.empty((b, h, n, d), dtype=torch.int8, device=device),
            torch.empty((b, h, n // GROUP, d), dtype=torch.bfloat16, device=device),
            torch.empty((b, h, n, d // GROUP), dtype=torch.bfloat16, device=device),
        )
        self.tail = tuple(
            torch.zeros((b, h, t - n, d), dtype=torch.bfloat16, device=device) for _ in range(2)
        )

    def reset(self):
        self.cursor = 0

    def bytes(self, used):
        if type(used) is not int or used < self.prompt or used > self.capacity:
            raise ValueError("Inconsistent KV utilization")
        return self.packed.bytes() + 4 * self.tail[0].shape[0] * self.tail[0].shape[1] * self.tail[
            0
        ].shape[3] * (used - self.end)

    def prefill(self, k, v, offset, left, *, arena=None):
        b, h, width, d = k.shape
        end = offset + width
        if (
            offset != self.cursor
            or offset % GROUP
            or offset < 0
            or width <= 0
            or end > self.prompt
            or width > self.tile
            or (end != self.prompt and width != self.tile)
            or k.shape != v.shape
            or k.shape[:2] != self.tail[0].shape[:2]
            or d != self.tail[0].shape[-1]
            or any(x.device != self.tail[0].device or x.dtype != torch.bfloat16 for x in (k, v))
            or left.shape != (b,)
            or left.dtype != torch.long
            or left.device != k.device
        ):
            raise ValueError("Incorrect causal prefill partition")
        history = (k, v)
        if offset:
            history = (
                tuple(k.new_empty((b, h, end, d)) for _ in range(2))
                if arena is None
                else arena.history(k, v, self.prompt, end)
            )
            self.packed.decode_into(offset, history)
            history[0][:, :, offset:].copy_(k)
            history[1][:, :, offset:].copy_(v)
        sealed = min(end, self.end) - offset
        if sealed:
            valid = torch.arange(offset, offset + sealed, device=k.device)[None, :] >= left[:, None]
            quant = pack(
                *(x[:, :, :sealed].masked_fill(~valid[:, None, :, None], 0) for x in (k, v))
            )
            self.packed.store(quant, offset)
        if end > self.end:
            for a, x in zip(self.tail, (k, v), strict=True):
                a[:, :, : end - self.end].copy_(x[:, :, sealed:])
        self.cursor = end
        # The current tile has its original BF16 K/V even when just encoded.
        return history

    def append(self, k, v, position):
        if (
            self.cursor != self.prompt
            or k.shape[2] != 1
            or position.shape != (1,)
            or position.dtype != torch.long
            or position.device != k.device
        ):
            raise ValueError("Append requires a completed prefill and one position")
        j = position - self.end
        for target, x in zip(self.tail, (k, v), strict=True):
            if (
                target.shape[:2] != x.shape[:2]
                or x.shape[-2:] != (1, target.shape[-1])
                or x.dtype != target.dtype
                or x.device != target.device
            ):
                raise ValueError("KV append shape mismatch")
            target.index_copy_(2, j, x)
        return self.tail
