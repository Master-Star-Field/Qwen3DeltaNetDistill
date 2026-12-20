"""Read the pinned GGUF v3 descriptors. Repack by copying untouched bytes verbatim."""

from __future__ import annotations

import hashlib
import math
import shutil
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from tracking import PROTOCOL, sha, write

F32, Q4, Q6, BF16 = 0, 12, 14, 30
TYPE = {0: "F32", 12: "Q4_K", 14: "Q6_K", 30: "BF16"}
SIZE = {F32: (1, 4), Q4: (256, 144), Q6: (256, 210), BF16: (1, 2)}
WIDTH = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
LIMIT = 2772477952
ALIGN = 32


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def padded(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


def byte_count(dims, kind):
    size, width = SIZE[kind]
    check(dims[0] % size == 0 and all(0 < d <= 2**24 for d in dims), "invalid GGML shape")
    return math.prod(dims) // size * width


@dataclass(frozen=True)
class Tensor:
    name: str
    dims: tuple
    kind: int
    offset: int

    @property
    def size(self):
        return byte_count(self.dims, self.kind)

    @property
    def layer(self):
        return int(self.name.split(".")[1]) if self.name.startswith("blk.") else None

    @property
    def family(self):
        return self.name.split(".")[2] if self.layer is not None else self.name.split(".")[0]

    def encode(self, kind, offset):
        n = self.name.encode()
        return (
            struct.pack("<Q", len(n))
            + n
            + struct.pack(
                "<I" + "Q" * len(self.dims) + "IQ", len(self.dims), *self.dims, kind, offset
            )
        )


class GGUF:
    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as f:
            data = f.read(11_000_000)
        magic, version, nt, nkv = struct.unpack_from("<4sIQQ", data)
        check(
            (magic, version) == (b"GGUF", 3) and nt in (426, 441) and nkv <= 100,
            "unexpected GGUF header",
        )
        pos = 24

        def read(fmt):
            nonlocal pos
            v = struct.unpack_from("<" + fmt, data, pos)
            pos += struct.calcsize("<" + fmt)
            return v

        def string():
            nonlocal pos
            size = read("Q")[0]
            pos += size
            check(pos <= len(data), "corrupt string")
            return data[pos - size : pos].decode()

        def skip(t, n):
            nonlocal pos
            if t == 8:
                for _ in range(n):
                    size = read("Q")[0]
                    pos += size
            else:
                pos += WIDTH[t] * n
            check(pos <= len(data), "corrupt metadata")

        self.meta = {}
        self.keys = {}
        for _ in range(nkv):
            k = string()
            check(k not in self.keys, "duplicate metadata")
            t = read("I")[0]
            self.keys[k] = pos
            if t == 9:
                subtype, n = read("IQ")
                check(n <= 1_000_000, "huge array")
                skip(subtype, n)
            elif t == 4:
                self.meta[k] = read("I")[0]
            else:
                skip(t, 1)
        self.prefix = data[:pos]
        check(self.meta.get("general.alignment", 32) == ALIGN, "unexpected alignment")
        check(
            self.meta["qwen35.block_count"] - self.meta["qwen35.nextn_predict_layers"] == 32,
            "not OCC",
        )
        ts = {}
        for _ in range(nt):
            n = string()
            rank = read("I")[0]
            check(1 <= rank <= 4 and n not in ts, "tensor descriptor")
            dims = read("Q" * rank)
            kind, offset = read("IQ")
            ts[n] = Tensor(n, dims, kind, offset)
        self.tensors = dict(sorted(ts.items(), key=lambda z: z[1].offset))
        self.start = padded(pos)
        self.payload = 0
        for t in self.tensors.values():
            check(t.offset == self.payload, "non-contiguous tensor")
            self.payload += padded(t.size)
        check(path.stat().st_size == self.start + self.payload, "size mismatch")
        check(
            sum(math.prod(t.dims) for t in ts.values() if t.layer != 32) == 4205751296,
            "wrong trunk",
        )

    def describe(self):
        rows = list(self.tensors.values())
        return dict(
            total_bytes=self.start + self.payload,
            metadata_bytes=self.start,
            tensor_bytes=self.payload,
            mtp_bytes=sum(t.size for t in rows if t.layer == 32),
            block_count=self.meta["qwen35.block_count"],
            nextn=self.meta["qwen35.nextn_predict_layers"],
            params=sum(math.prod(t.dims) for t in rows),
            types=dict(Counter(TYPE[t.kind] for t in rows)),
            storage={TYPE[k]: sum(t.size for t in rows if t.kind == k) for k in TYPE},
            q6=[t.name for t in rows if t.kind == Q6],
        )


def spaced(items, n):
    check(0 < n <= len(items), "incorrect count")
    return [items[(2 * i + 1) * len(items) // (2 * n)] for i in range(n)]


def plan(src, variant):
    check(
        src.payload == LIMIT and variant in PROTOCOL["variants"] and variant != "teacher",
        "bad source or mode",
    )
    drop = variant == "text" or variant.startswith("boost_")
    keep = [t for t in src.tensors.values() if not drop or t.layer != 32]
    main = [t for t in keep if t.layer != 32]
    chosen = {t.name: t.kind for t in keep}
    demote = {"embed4": "token_embd", "qkv4": "attn_qkv", "v4": "attn_v", "down4": "ffn_down"}
    if variant in demote or variant == "flat4":
        for t in main:
            if t.kind == Q6 and (variant == "flat4" or t.family == demote[variant]):
                chosen[t.name] = Q4
    if variant == "flip":
        for t in main:
            if t.family in ("attn_qkv", "ffn_down", "attn_v"):
                chosen[t.name] = {Q4: Q6, Q6: Q4}[t.kind]
    if variant in ("boost_out", "boost_qkv"):
        family = "ssm_out" if variant == "boost_out" else "attn_qkv"
        for t in main:
            if t.family in (family, "attn_v") and t.kind == Q4:
                chosen[t.name] = Q6
    if variant in ("boost_down", "boost_gate"):
        family = "ffn_down" if variant == "boost_down" else "ffn_gate"
        for t in spaced([t for t in main if t.kind == Q4 and t.family == family], 12):
            chosen[t.name] = Q6
    size = sum(padded(byte_count(t.dims, chosen[t.name])) for t in keep)
    check(size <= LIMIT and (variant != "flip" or size == LIMIT), "payload limit")
    return chosen, size


def header(src, chosen):
    meta = bytearray(src.prefix)
    struct.pack_into("<Q", meta, 8, len(chosen))
    if len(chosen) < len(src.tensors):
        struct.pack_into("<I", meta, src.keys["qwen35.block_count"], 32)
        struct.pack_into("<I", meta, src.keys["qwen35.nextn_predict_layers"], 0)
    offset = 0
    for name, k in chosen.items():
        t = src.tensors[name]
        meta.extend(t.encode(k, offset))
        offset += padded(byte_count(t.dims, k))
    meta.extend(bytes(padded(len(meta)) - len(meta)))
    return meta


def piece_name(t, kind):
    return f"{t.name}.{TYPE[kind]}.bin"


def export(data, variant, bank=None):
    f = data / "OCC-4B-Q4_K_M.gguf"
    check(sha(f) == PROTOCOL["sha256"]["Q4_K_M"], "damaged input")
    src = GGUF(f)
    chosen, size = plan(src, variant)
    dst = data / (variant + ".gguf")
    check(
        not dst.exists() and not dst.is_symlink() and not dst.with_suffix(".json").exists(),
        "conflict",
    )
    check(shutil.disk_usage(data).free > size + 5 * 2**30, "storage")
    changes = {}
    h = hashlib.sha256()
    with dst.open("xb") as out, f.open("rb") as inp:

        def push(b):
            h.update(b)
            out.write(b)

        push(header(src, chosen))
        for name, k in chosen.items():
            t = src.tensors[name]
            if t.kind == k:
                inp.seek(src.start + t.offset)
                left = padded(t.size)
                while left:
                    buf = inp.read(min(left, 2**22))
                    check(buf, "unexpected EOF")
                    left -= len(buf)
                    push(buf)
            else:
                piece = data / "bank" / piece_name(t, k)
                check(piece.stat().st_size == byte_count(t.dims, k), "bank tensor size")
                check(sha(piece) == bank[piece.name], "replacement hash mismatch")
                changes[name] = TYPE[k]
                with piece.open("rb") as stream:
                    for part in iter(lambda: stream.read(2**22), b""):
                        push(part)
                push(bytes(padded(piece.stat().st_size) - piece.stat().st_size))
    new = GGUF(dst)
    check(
        new.payload == size and {n: t.kind for n, t in new.tensors.items()} == chosen,
        "wrong export",
    )
    info = dict(variant=variant, sha256=h.hexdigest(), changed=changes, **new.describe())
    write(dst.with_suffix(".json"), info)
    return info
