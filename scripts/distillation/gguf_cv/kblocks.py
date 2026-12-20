"""Independent unpacking for the Loop-60 replay. Validated against ggml_get_type_traits."""

import numpy as np


def unpack(raw, kind):
    if kind == 12:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 144)
        d = b[:, :4].copy().view("<f2").astype("f")
        a, m, t = b[:, 4:8], b[:, 8:12], b[:, 12:16]
        scales = np.concatenate([a & 63, (t & 15) | ((a >> 6) << 4)], 1)
        minima = np.concatenate([m & 63, (t >> 4) | ((m >> 6) << 4)], 1)
        bits = b[:, 16:].reshape(-1, 4, 32)
        q = np.stack([bits & 15, bits >> 4], 2).reshape(-1, 8, 32)
        return ((d[:, 0:1] * scales)[:, :, None] * q - (d[:, 1:2] * minima)[:, :, None]).reshape(-1)
    if kind == 14:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210)
        d = b[:, 208:210].copy().view("<f2").astype("f")
        scales = b[:, 192:208].view("i1")
        lo = b[:, :128].reshape(-1, 2, 2, 32)
        hi = b[:, 128:192].reshape(-1, 2, 32)
        upper = np.stack([(hi >> s) & 3 for s in (0, 2, 4, 6)], 2)
        q = (np.concatenate([lo & 15, lo >> 4], 2) | (upper << 4)).astype("f") - 32
        return ((d * scales)[:, :, None] * q.reshape(-1, 16, 16)).reshape(-1)
    raise ValueError("only Q4_K and Q6_K are supported")
