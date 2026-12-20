"""Question-level inference for matched splits. One cluster per question, stratified by task."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np


class Paired:
    """One deterministic bootstrap shared by all columns and arms for a split."""

    def __init__(self, rows, seed=20261220, reps=10000):
        self.keys = [(r["uid"], r["task"]) for r in rows]
        if len(set(r[0] for r in self.keys)) != len(rows) or not rows:
            raise ValueError("duplicate or empty panel")
        self.tasks = sorted(Counter(t for _, t in self.keys))
        self.n = len(rows)
        self.groups = {}
        self.weights = np.zeros((reps, self.n), dtype=np.float64)
        rng = np.random.default_rng(seed)
        for t in self.tasks:
            ids = [j for j, (_, task) in enumerate(self.keys) if task == t]
            self.groups[t] = ids
            k = len(ids)
            self.weights[:, ids] = rng.multinomial(k, np.full(k, 1 / k), size=reps)
        if not (self.weights.sum(1) == self.n).all():
            raise ValueError("invalid bootstrap")
        self.weights /= self.n

    def validate(self, rows):
        if self.keys != [(r["uid"], r["task"]) for r in rows]:
            raise ValueError("mismatched ordering or domains")

    def interval(self, values):
        x = np.asarray(values, dtype=np.float64)
        if x.ndim not in (1, 2) or len(x) != self.n or not np.isfinite(x).all():
            raise ValueError("invalid paired values")
        return np.quantile(self.weights @ x, [0.025, 0.975], axis=0)

    def difference(self, left, right, fields):
        """Return left minus right, pairing questions before resampling."""
        self.validate(left)
        self.validate(right)
        values = np.asarray(
            [[a[k] - b[k] for k in fields] for a, b in zip(left, right, strict=True)],
            dtype=np.float64,
        )
        ci = self.interval(values)
        means = values.mean(0)
        return {
            key: dict(delta=float(means[j]), low=float(ci[0, j]), high=float(ci[1, j]))
            for j, key in enumerate(fields)
        }

    def choices(self, rows, baseline):
        self.validate(rows)
        self.validate(baseline)
        if any(a["gold"] != b["gold"] for a, b in zip(rows, baseline, strict=True)):
            raise ValueError("different answer key")
        a = np.array([r["pred"] == r["gold"] for r in rows], dtype=int)
        b = np.array([r["pred"] == r["gold"] for r in baseline], dtype=int)
        wins = int(np.sum(a > b))
        losses = int(np.sum(a < b))
        changes = sum(r["pred"] != s["pred"] for r, s in zip(rows, baseline, strict=True))
        discordant = wins + losses
        tail = sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1))
        p = min(1.0, (2 * tail) / (1 << discordant))
        return dict(
            wins=wins,
            losses=losses,
            changed=changes,
            both_wrong_change=changes - discordant,
            correct=int(a.sum()),
            base_correct=int(b.sum()),
            mcnemar_exact=p,
        )

    def stability(self, left, right, key="kl"):
        self.validate(left)
        self.validate(right)
        d = np.asarray([r[key] - s[key] for r, s in zip(left, right, strict=True)], dtype=float)
        if not np.isfinite(d).all():
            raise ValueError("invalid observation")
        leave_out = []
        if len(self.tasks) > 1:
            leave_out = [float(np.delete(d, j).mean()) for j in self.groups.values()]
        return dict(
            lower=int((d < 0).sum()),
            higher=int((d > 0).sum()),
            ties=int((d == 0).sum()),
            median=float(np.median(d)),
            trimmed_mean=float(np.sort(d)[self.n // 20 : self.n - self.n // 20].mean()),
            by_task={t: float(d[ids].mean()) for t, ids in self.groups.items()},
            without_one_task=leave_out,
        )
