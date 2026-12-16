"""Finite-sample low-rank limits for recurrent maps, with no benchmark access.

Given row-stacked changes D, a bank with k total output directions cannot
explain more than the k leading singular components. The same bound holds
when a gate is a different arbitrary scalar for every direction and token.
It does not constrain an end-to-end retrained network with different inputs.
"""

import math
from collections import Counter

import torch

RANKS = (32, 64, 128, 256)


def energy(x):
    return float(x.double().square().sum())


def gram(x, *, vectors):
    if x.ndim != 2 or len(x) == 0 or not torch.is_floating_point(x) or not torch.isfinite(x).all():
        raise ValueError("Finite activation matrix required")
    x = x.double()
    g = x @ x.T
    if vectors:
        values, u = torch.linalg.eigh(g)
        u = u.flip(1)
    else:
        values = torch.linalg.eigvalsh(g)
        u = None
    s = values.flip(0).clamp_min(0)
    if not torch.isfinite(s).all() or not math.isclose(
        energy(x), float(s.sum()), rel_tol=1e-8, abs_tol=1e-10
    ):
        raise ArithmeticError("Invalid activation spectrum")
    return s, u


def residuals(s, ranks):
    return [float(s[k:].sum()) for k in ranks]


def fit_error(train, held, ranks=RANKS):
    """Fit optimal output directions on train and apply the same projector on held."""
    if (
        train.shape[1:] != held.shape[1:]
        or train.device != held.device
        or not ranks
        or any(type(k) is not int or k < 0 for k in ranks)
        or held.ndim != 2
        or not len(held)
        or not torch.isfinite(held).all()
    ):
        raise ValueError("Incompatible check data or rank")
    s, u = gram(train, vectors=True)
    threshold = s[0] * max(train.shape) * torch.finfo(s.dtype).eps
    keep = min(max(ranks), int((s > threshold).sum()))
    directions = (train.double().T @ u[:, :keep]) / s[:keep].sqrt()
    captured = (held.double() @ directions).square().sum(0)
    total = energy(held)
    if float(captured.sum()) > total * (1 + 1e-7) + 1.0e-9:
        raise ArithmeticError("Non-orthogonal projection")
    return dict(
        train=residuals(s, ranks), held=[max(0.0, total - float(captured[:k].sum())) for k in ranks]
    )


def recenter(y):
    """Orthogonal depth contrasts. Centering cancels any common base, even a learned one."""
    if len(y) != 3 or len({v.shape for v in y}) != 1 or y[0].ndim != 2:
        raise ValueError("Need three outputs on identical rows")
    a, b, c = (v.double() for v in y)
    return torch.cat(((b - a) / math.sqrt(2), (2 * c - a - b) / math.sqrt(6)), dim=0)


def recode(core, weight, bits, group=64):
    """Simulated symmetric quantization for an error reference, without packing."""
    if (
        core.shape != weight.shape
        or core.ndim != 2
        or core.dtype != weight.dtype
        or core.shape[-1] % group
        or bits not in (4, 6)
    ):
        raise ValueError("Invalid code budget")
    largest = 2 ** (bits - 1) - 1
    diff = (weight.float() - core.float()).reshape(-1, group)
    step = (diff.abs().amax(1, keepdim=True) / largest).to(torch.bfloat16).float()
    codes = (diff / step.clamp_min(1.0e-30)).round().clamp(-largest, largest)
    return (core.float() + (codes * step).reshape_as(core)).to(core.dtype)


def norm(errors, den):
    if not den > 0 or not math.isfinite(den) or any(x < 0 or not math.isfinite(x) for x in errors):
        raise ValueError("Invalid energy")
    return [math.sqrt(x / den) for x in errors]


def audit(weights, fit, held, ranks=RANKS):
    """Rows for each of the three visits have distinct, recorded inputs."""
    if (
        len(weights) != 3
        or len(fit) != 3
        or len(held) != 3
        or len({v.shape for v in weights}) != 1
        or any(x.ndim != 2 or x.shape[-1] != weights[0].shape[-1] for x in (*fit, *held))
        or len({len(v) for v in fit}) != 1
        or len({len(v) for v in held}) != 1
    ):
        raise ValueError("Expected three compatible projections and input populations")
    core = weights[0]
    train_energy = held_energy = 0.0
    totals = {k: [0.0] * len(ranks) for k in ("train", "held")}
    joint = []
    qerrors = [0.0, 0.0]
    for step in (1, 2):
        actual = weights[step]
        b = fit[step].double()
        a = held[step].double()
        target = a @ actual.double().T
        train_energy += energy(b @ actual.double().T)
        held_energy += energy(target)
        delta = actual.double() - core.double()
        observed = a @ delta.T
        joint.append(observed)
        by_rank = fit_error(b @ delta.T, observed, ranks)
        for k, values in by_rank.items():
            totals[k] = [p + q for p, q in zip(totals[k], values, strict=True)]
        for idx, bits in enumerate((4, 6)):
            quant = recode(core, actual, bits)
            qerrors[idx] += energy(a @ (quant.double() - actual.double()).T)
    # Fixed first matrix. Both visit-specific corrections can be mixed arbitrarily.
    singular, _ = gram(torch.cat(joint), vectors=False)
    bank = residuals(singular, [2 * r for r in ranks])
    # Counterfactual: apply all three weights to the same first-visit inputs.
    # This additional test removes the assumption that the first weight is frozen.
    matched = [held[0].double() @ w.double().T for w in weights]
    matched_energy = sum(energy(y) for y in matched)
    contrast = recenter(matched)
    spectrum, _ = gram(contrast, vectors=False)
    movable = residuals(spectrum, [2 * r for r in ranks])
    if any(
        v > h * (1 + 1.0e-6) + held_energy * 1.0e-8
        for v, h in zip(bank, totals["held"], strict=True)
    ):
        raise ArithmeticError("An oracle bound exceeded the static estimate")
    return dict(
        shape=list(core.shape),
        ranks=list(ranks),
        train_energy=train_energy,
        held_energy=held_energy,
        matched_energy=matched_energy,
        fit_error=norm(totals["train"], train_energy),
        test_error=norm(totals["held"], held_energy),
        fixed_lower=norm(bank, held_energy),
        moving_lower=norm(movable, matched_energy),
        quant_error=norm(qerrors, held_energy),
        fixed_trace=energy(torch.cat(joint)),
        moving_trace=energy(contrast),
        fixed_spectrum=singular.cpu().tolist(),
        moving_spectrum=spectrum.cpu().tolist(),
    )


def sample_rows(length, count=8):
    if not length >= count > 0:
        raise ValueError("Too few source tokens")
    return [(2 * i + 1) * length // (2 * count) for i in range(count)]


@torch.inference_mode()
def collect(engine, prompts, layers, count=8):
    """Collect deterministic non-padding input rows on teacher-independent train prefixes."""
    from occ_distill.models.loop_delta import LoopLinear

    if not layers or len(dict(layers)) != len(layers) or not prompts:
        raise ValueError("Invalid projection list or empty data")
    data = {name: [[] for _ in range(3)] for name, _ in layers}
    visits = Counter()

    def attach(name):
        def receive(mod, args, kwargs):
            d = kwargs["depth"]
            hidden = args[0].reshape(-1, args[0].shape[-1])
            if (
                type(d) is not int
                or d not in (0, 1, 2)
                or len(hidden) != width
                or hidden.shape[-1] != mod.weight.shape[-1]
                or visits[name, d] != episode
            ):
                raise ValueError("Unexpected projection input or visit order")
            data[name][d].append(hidden.index_select(0, pick))
            visits[name, d] += 1

        return receive

    hooks = []
    try:
        for name, layer in layers:
            if not isinstance(layer, LoopLinear) or layer.training:
                raise ValueError("Expected frozen loop layers")
            hooks.append(layer.register_forward_pre_hook(attach(name), with_kwargs=True))
        for episode, prompt in enumerate(prompts):
            width = len(prompt)
            pick = torch.tensor(sample_rows(width, count), device=layers[0][1].weight.device)
            engine.prefill([prompt], max_new=1, pad_id=0)
            if sum(visits.values()) != 3 * len(layers) * (episode + 1):
                raise ValueError("Missing or repeated projection in prompt")
    finally:
        for hook in hooks:
            hook.remove()
        engine.release_batch()
    if visits != Counter({(name, d): len(prompts) for name, _ in layers for d in range(3)}):
        raise ValueError("Missing or repeated projection")
    return {name: [torch.cat(v) for v in rows] for name, rows in data.items()}
