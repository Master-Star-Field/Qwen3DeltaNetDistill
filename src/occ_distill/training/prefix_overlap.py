"""Identify exact train/dev token prefixes without storing raw text or scoring cutoffs."""

import sys
from array import array
from bisect import bisect_left


def encoded(ids):
    raw = array("I", ids)
    if raw.itemsize != 4:
        raise ValueError("Unsigned 32-bit arrays required")
    if sys.byteorder == "little":
        raw.byteswap()
    return raw.tobytes()


def match(a, b):
    if len(a) % 4 or len(b) % 4:
        raise ValueError("Partial token")
    low, high = 0, min(len(a), len(b)) // 4
    while low < high:
        n = (low + high + 1) // 2
        if a[: 4 * n] == b[: 4 * n]:
            low = n
        else:
            high = n - 1
    return low


def prefix_table(train, dev, threshold=128, *, audit_contained=False):
    """Either immediate sorted neighbor attains the longest common prefix."""
    if type(threshold) is not int or threshold < 2:
        raise ValueError("Invalid cutoff")
    bank = sorted(encoded(t["ids"]) for t in train)
    if not bank or not dev:
        raise ValueError("Empty split")
    results = []
    for row in dev:
        data = encoded(row["ids"])
        pos = bisect_left(bank, data)
        near = bank[max(0, pos - 1) : pos + 1]
        width = max(match(v, data) for v in near)
        total = len(data) // 4
        if total < 2 or (width >= total and not audit_contained):
            raise ValueError("Full validation episode repeated in the training prefixes")
        results.append(
            dict(
                id=row["record_id"],
                domain=row["recovery_domain"],
                width=width,
                length=total,
                excluded=width - 1 if width >= threshold or width == total else 0,
            )
        )
    return results
