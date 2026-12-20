"""NumPy interface to the CPU backend. No GPU backend or service is loaded."""

from __future__ import annotations

import ctypes as c
import os
from pathlib import Path

import numpy as np


class Engine:
    def __init__(self, path: Path):
        path = path.resolve(strict=True)
        self.directory = os.add_dll_directory(str(path))
        self.handles = [c.CDLL(str(path / f)) for f in ("ggml-base.dll", "ggml.dll", "llama.dll")]
        self.lib = c.CDLL(str(path / "occ_cpu.dll"))
        cpu = path / "ggml-cpu-alderlake.dll"
        i, p, s = c.c_int, c.c_void_p, c.c_char_p
        for name, result, args in [
            ("startup", i, [s]),
            ("load_file", i, [s, i, i, p]),
            ("unload", None, []),
            ("tokenize", i, [s, i, p, i]),
            ("score", i, [p, i, p, i, p]),
            ("quant", c.c_size_t, [i, p, p, i, i]),
            ("decode_block", i, [i, p, p, c.c_int64]),
        ]:
            f = getattr(self.lib, name)
            f.restype = result
            f.argtypes = args
        if self.lib.startup(os.fsencode(cpu)):
            raise RuntimeError("CPU backend init")
        self.nv = 0

    def load(self, f: Path, threads=7, nctx=512):
        layers = np.zeros(2, dtype=np.int32)
        self.nctx = nctx
        self.nv = self.lib.load_file(
            os.fsencode(f.resolve(strict=True)), threads, nctx, layers.ctypes.data
        )
        if self.nv != 248320 or int(layers[0]) not in (32, 33):
            raise RuntimeError(f"Unexpected model: {self.nv}, {layers}")
        self.layers = layers.tolist()

    def close(self):
        self.lib.unload()
        self.nv = 0

    def tokens(self, text):
        raw = text.encode()
        ids = np.empty(len(raw) + 32, dtype=np.int32)
        n = self.lib.tokenize(raw, len(raw), ids.ctypes.data, len(ids))
        if not 0 < n <= len(ids):
            raise ValueError(f"bad token count {n}")
        return ids[:n].copy()

    def logits(self, ids, rows):
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        rows = np.ascontiguousarray(rows, dtype=np.int32)
        if (
            ids.ndim != 1
            or rows.ndim != 1
            or not 1 <= ids.size <= self.nctx
            or np.any((ids < 0) | (ids >= self.nv))
        ):
            raise ValueError("invalid token sequence")
        out = np.zeros((len(rows), self.nv), dtype=np.float32)
        rc = self.lib.score(ids.ctypes.data, len(ids), rows.ctypes.data, len(rows), out.ctypes.data)
        if rc or not np.isfinite(out).all():
            raise RuntimeError(f"llama_decode: {rc}")
        return out

    def quant(self, x, kind):
        if kind not in (12, 14) or x.ndim != 2 or x.shape[1] % 256:
            raise ValueError("bad matrix or type")
        x = np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty(x.size // 256 * {12: 144, 14: 210}[kind], dtype=np.uint8)
        n = self.lib.quant(kind, x.ctypes.data, out.ctypes.data, *x.shape)
        if n != out.size:
            raise RuntimeError("bad quantization size")
        return out

    def decode(self, raw, kind):
        size = {12: 144, 14: 210}[kind]
        x = np.frombuffer(raw, dtype=np.uint8)
        if len(x) % size:
            raise ValueError("incomplete block")
        out = np.empty(len(x) // size * 256, dtype=np.float32)
        if self.lib.decode_block(kind, x.ctypes.data, out.ctypes.data, out.size):
            raise RuntimeError("bad conversion")
        return out
