"""Budget prediction and second-order skip costs fitted after distillation.

At inference the policy sees only a prefix after the second complete group.
The four costs are changes vs the same student's own full path. No domain,
answer, prompt id or reference signal is an input to the routing network.
"""

import math
import random
from itertools import combinations
from collections import Counter, defaultdict

import torch
import torch.nn.functional as F
from torch import nn

from .protocol import MASKS

TERMS = MASKS[1:16]
RISK_KEYS = ("KL", "CE_text", "CE_answer", "task_failure")
DESIGN = tuple(tuple(int(set(term) <= set(m)) for term in TERMS) for m in MASKS)
DEPTH = tuple(len(m) for m in MASKS)


class Prefix:
    def __init__(self, length):
        if length < 1:
            raise ValueError("empty routing prefix")
        self.total = None
        self.left = self.length = length
        self.last = None

    def add(self, h):
        if not self.left:
            return
        if h.ndim != 3 or h.shape[0] != 1:
            raise ValueError("only one request per prefix")
        z = h[0, : self.left].detach().float()
        self.left -= len(z)
        v = z.sum(0)
        self.total = v if self.total is None else self.total + v
        self.last = z[-1].clone()

    def value(self):
        if self.left:
            raise ValueError("incomplete routing prefix")

        def rms(x):
            return F.rms_norm(x, x.shape, eps=1e-6)

        return torch.cat(
            [
                rms(self.total / self.length),
                rms(self.last),
                self.last.new_tensor([math.log1p(self.length) / 10]),
            ]
        )


class Router(nn.Sequential):
    def __init__(self, width=5121):
        super().__init__(nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, 64))

    def predict(self, x):
        v = self(x).float()
        design = v.new_tensor(DESIGN)
        return v[..., :4], design @ v[..., 4:].reshape(*v.shape[:-1], 15, 4)


def paths(subset):
    return tuple(m for m in MASKS if set(m) <= set(subset))


def label_schedule(units, c):
    """Per domain 120 pairs, 40 triples. Include all their counterfactuals."""
    rng = random.Random(c["seed"] + 31)
    schedule = {}
    for dom, n in sorted(Counter(u["domain"] for u in units).items()):
        if n != 160:
            raise ValueError("router_fit must have 160 requests per domain")
        subsets = []
        for k, reps in [(2, 12), (3, 4)]:
            subsets += list(combinations(range(2, 7), k)) * reps
        rng.shuffle(subsets)
        schedule[dom] = subsets
    result = [paths(schedule[u["domain"]].pop()) for u in units]
    plan = c["router"]["router_labels"]
    if (
        sum(map(len, result)) != plan["scored_paths"]
        or sum(len(x) == 4 for x in result) != plan["paired_1x2"]
        or sum(len(x) == 8 for x in result) != plan["paired_1x3"]
    ):
        raise ValueError("trajectory budget mismatch")
    return result


def scales(c):
    t = c["router"]["thresholds_design"]
    return (
        t["mean_delta_kl"],
        t["mean_delta_ce_all"],
        t["mean_delta_ce_answer"],
        c["router"]["fit"]["task_failure_scale"],
    )


def targets(costs, c):
    """Missing counterfactuals are not treated as successful or unsuccessful."""
    target = torch.zeros(len(MASKS), 4)
    visible = torch.zeros(len(MASKS), dtype=torch.bool)
    for m, r in costs.items():
        i = MASKS.index(m)
        visible[i] = True
        target[i] = torch.tensor(
            [(r[k] - costs[()][k]) / scale for k, scale in zip(RISK_KEYS, scales(c), strict=True)]
        )
    if not visible[0] or not torch.isfinite(target).all():
        raise ValueError("invalid router supervision")
    good = visible & (target.amax(-1) <= 1)
    label = torch.tensor(DEPTH)[good].max()
    return target, visible, label


def router_loss(pred, values, visible, labels, c):
    logits, risks = pred
    visits = torch.tensor(DEPTH, device=risks.device)
    valid = visible & visits.gt(0)
    regression = (
        F.smooth_l1_loss(risks, values, reduction="none").mean(-1) * valid
    ).sum() / valid.sum().clamp_min(1)

    def differences(x):
        worst = x.amax(-1)
        return worst[:, :, None] - worst[:, None, :]

    gaps = differences(values)
    pairs = (
        valid[:, :, None] & valid[:, None, :] & (visits[:, None] == visits[None, :]) & (gaps > 0.05)
    )
    ranking = (F.softplus(-differences(risks)) * pairs).sum() / pairs.sum().clamp_min(1)
    available = (
        visible[:, :, None] & (visits[:, None] == torch.arange(4, device=risks.device))
    ).any(1)
    classification = F.cross_entropy(logits.masked_fill(~available, -torch.inf), labels)
    weights = c["router"]["fit"]
    return (
        regression
        + weights["rank_weight"] * ranking
        + weights["classification_weight"] * classification
    )


def fit(x, y, visible, labels, c, logger=None):
    """CPU fit, always start from a known seed; calibration has no optimizer."""
    if not torch.isfinite(x).all() or x.size(1) != 5121:
        raise ValueError("bad feature batch")
    a = c["router"]["fit"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(c["seed"] + 91)
        router = Router()
        opt = torch.optim.AdamW(router.parameters(), lr=a["lr"])
        for epoch in range(1, a["epochs"] + 1):
            total = 0
            for i in torch.randperm(len(x)).split(a["batch"]):
                loss = router_loss(router.predict(x[i]), y[i], visible[i], labels[i], c)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(router.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
                total += float(loss.detach()) * len(i)
            if logger:
                logger(epoch, total / len(x))
    return router.eval().requires_grad_(False).bfloat16()


@torch.inference_mode()
def candidates(router, x):
    """Cheapest predicted-risk mask per skip count. No calibration labels here."""
    if router is None or not torch.isfinite(x).all():
        return []
    p = next(router.parameters())
    with torch.autocast(p.device.type, enabled=False):
        logits, risks = router.predict(x.to(device=p.device, dtype=p.dtype))
    if not torch.isfinite(risks).all() or not torch.isfinite(logits).all():
        return []
    probs = logits.softmax(-1).cpu().tolist()
    scores = risks.amax(-1).cpu().tolist()
    result = []
    for n in (1, 2, 3):
        i = min((i for i, v in enumerate(DEPTH) if v == n), key=lambda i: scores[i])
        result.append(dict(mask=MASKS[i], risk=scores[i], confidence=sum(probs[n:])))
    return result


FULL = {"max_skips": 0, "threshold": 0.0, "confidence": 1.0}


def select(offers, policy):
    accepted = [
        tuple(o["mask"])
        for o in offers
        if len(o["mask"]) <= policy["max_skips"]
        and o["risk"] <= policy["threshold"]
        and o["confidence"] >= policy["confidence"]
    ]
    return max(accepted, key=len, default=())


def summarize(records, policy, c):
    """Compute held-out paired risks; reject unsupported triples or bad domains."""
    stats = defaultdict(list)
    used = Counter()
    for domain, offers, costs in records:
        mask = select(offers, policy)
        used[len(mask)] += 1
        row = [costs[mask][k] - costs[()][k] for k in RISK_KEYS]
        if not all(math.isfinite(t) for t in row):
            raise ValueError("nonfinite calibration")
        stats["all"].append(row)
        stats[domain].append(row)
        if mask:
            stats[f"skip_{len(mask)}"].append(row)

    def means(v):
        return [sum(col) / len(v) for col in zip(*v, strict=True)]

    opt = c["router"]["fit"]
    allowed = True
    summary = {}
    for group, v in stats.items():
        values = means(v)
        summary[group] = dict(zip(RISK_KEYS, values, strict=True))
        mult = 1 if group == "all" or group.startswith("skip_") else opt["max_domain_multiplier"]
        if any(x > mult * y for x, y in zip(values, scales(c), strict=True)):
            allowed = False
        if group.startswith("skip_") and len(v) < opt["min_calibration_support"]:
            allowed = False
    if policy["max_skips"] and used[policy["max_skips"]] < opt["min_calibration_support"]:
        allowed = False
    visits = 24 - sum(i * n for i, n in used.items()) / len(records)
    return dict(
        policy=dict(policy), mean_visits=visits, skip_counts=dict(used), delta=summary, safe=allowed
    )


def calibrate(records, c):
    if len(records) != 560 or set(Counter(r[0] for r in records).values()) != {80}:
        raise ValueError("expected the complete balanced calibration fold")
    f = c["router"]["fit"]
    trials = [summarize(records, FULL, c)]
    for k in (1, 2, 3):
        for threshold in f["threshold_grid"]:
            for confidence in f["min_confidence"]:
                trials.append(
                    summarize(
                        records, dict(max_skips=k, threshold=threshold, confidence=confidence), c
                    )
                )
    allowed = [t for t in trials if t["safe"]]

    def key(t):
        v = t["mean_visits"]
        return (max(22, v), abs(v - 22), max(t["delta"]["all"].values()), t["policy"]["max_skips"])

    return dict(selected=min(allowed, key=key), trials=trials)
