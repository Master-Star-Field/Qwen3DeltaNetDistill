"""Can a fixed extrapolation of the first visit replace the second?

No gradient, skip, benchmark scoring or generation. Fit on 64 distinct
student trajectories, measure on the next 64. Each record gets equal weight.
"""

import argparse
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.models.loop_delta import DEFAULT_SCHEDULE, LoopDeltaDecoder
from occ_distill.evaluation.fold_probe import PARENT, STORED
from occ_distill.evaluation.paired_reasoning import read, identities
from occ_distill.evaluation.lowbit_calibration import SPEC, MANIFEST, split_prompts

PLAN = dict(
    signatures=SPEC["ids_sha256"],
    tokens=SPEC["tokens"],
    limit=SPEC["limit"],
    episodes=64,
    split="train",
    groups=8,
    width=2560,
    visit=1,
    max_fraction=0.5,
    methods=["skip", "mix", "extrapolate", "diagonal"],
)


def validate(cfg):
    if (
        cfg["mix_study"] != PLAN
        or cfg["manifest_sha256"] != MANIFEST
        or cfg["active_groups"] != list(range(8))
        or cfg["models"] != {"OCC": None, "Loop": PARENT}
        or cfg["controls"]
        or cfg["seed"] != 2926
        or MANIFEST not in cfg["inputs"].values()
    ):
        raise ValueError("Unpinned input-mixing probe")


def moments(x, z, y):
    """Sufficient statistics for one prefix. No cross-record weighting by length."""
    if x.shape != z.shape or x.shape != y.shape or x.ndim != 3 or x.size(0) != 1 or not x.numel():
        raise ValueError("Expected a single, unpadded sequence")
    u = y[0].double() - z[0].double()
    v = x[0].double() - z[0].double()
    uv = u * v
    vv = v.square()
    # Optimistic scalar fitted on the very token being predicted, not deployable.
    energy = vv.sum(-1)
    oracle = torch.where(energy > 0, uv.sum(-1).square() / energy, 0.0)
    return torch.stack((u.square().mean(0), uv.mean(0), vv.mean(0))), oracle.mean()


def fit(stats):
    _, cross, energy = stats.mean(0).unbind()
    raw = torch.where(energy > 0, cross / energy, 0.0)
    a = torch.where(energy.sum() > 0, cross.sum() / energy.sum(), 0.0)
    return dict(
        skip=torch.zeros_like(a),
        mix=a.clamp(0, 1),
        extrapolate=a.clamp(-1, 1),
        diagonal=raw.clamp(-1, 1),
    )


def evaluate(part, coefs):
    stats = torch.stack([x[0] for x in part]).cpu()
    oracle = torch.stack([x[1] for x in part]).cpu()
    uu, uv, vv = stats.unbind(1)
    norm = uu.sum(-1)
    if not torch.isfinite(stats).all() or not torch.isfinite(oracle).all() or norm.sum() <= 0:
        raise ValueError("No measurable update or nonfinite trajectory")
    errors = {}
    ratios = {}
    for method, coef in coefs.items():
        error = (uu - 2 * uv * coef + vv * coef.square()).sum(-1)
        if not torch.isfinite(error).all() or (error < -1e-10 * norm).any():
            raise ValueError("Invalid residual")
        errors[method] = error.clamp_min(0).tolist()
        ratios[method] = float(error.clamp_min(0).sum() / norm.sum())
    return dict(
        mean=stats.mean(0).tolist(), errors=errors, ratios=ratios, explained_oracle=oracle.tolist()
    )


def measure(fit_part, test_part):
    # The second split cannot affect any coefficient.
    coefs = fit(torch.stack([x[0] for x in fit_part]).cpu())
    train = evaluate(fit_part, coefs)
    held = evaluate(test_part, coefs)
    eligible = [k for k, v in held["ratios"].items() if v <= PLAN["max_fraction"]]
    return dict(
        train=train,
        held=held,
        coefficients={k: t.tolist() for k, t in coefs.items()},
        eligible=eligible,
    )


@torch.inference_mode()
def collect(engine, prompts, layers, channels=2560):
    """Observe genuine prefill trajectories. Restore all methods even if prefill fails."""
    if not prompts or not layers or len({id(x) for x in layers}) != len(layers):
        raise ValueError("Expected a nonempty collection of distinct cells")
    rows = [[] for _ in layers]
    entered = []
    order = []
    expected = [(i, d) for i in range(len(layers)) for d in DEFAULT_SCHEDULE]

    def observe(i, iterate):
        x = z = None

        def receive(hidden, depth, cache, valid, scan):
            nonlocal x, z
            if (
                len(order) == len(expected)
                or expected[len(order)] != (i, depth)
                or hidden.shape != (1, width, channels)
            ):
                raise ValueError("Visit order or prefix shape mismatch")
            order.append((i, depth))
            out = iterate(hidden, depth, cache, valid, scan)
            if depth == 0:
                x, z = hidden, out
            elif depth == 1:
                rows[i].append(moments(x, z, out))
                x = z = None
            return out

        return receive

    try:
        for i, cell in enumerate(layers):
            if (
                cell.training
                or tuple(cell.schedule) != DEFAULT_SCHEDULE
                or "_iterate" in vars(cell)
            ):
                raise ValueError("Need frozen, unmodified visits")
            cell._iterate = observe(i, cell._iterate)
            entered.append(cell)
        for prompt in prompts:
            width = len(prompt)
            order.clear()
            engine.prefill([prompt], max_new=1, pad_id=0)
            if order != expected:
                raise ValueError("Omitted visit in trajectory")
    finally:
        for cell in entered:
            del cell._iterate
        engine.release_batch()
    return rows


@torch.inference_mode()
def run(cfg):
    from occ_distill.evaluation.engine import Engine
    from occ_distill.data.holdout_guard import verify_inputs
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files
    from occ_distill.evaluation.loader_probe import memory

    validate(cfg)
    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, cfg)
    verify_evaluation_files(cfg)
    folder = ROOT.parent / ("loop-guarded-" + MANIFEST[:12])
    verify_inputs(folder, ROOT / "data/evaluation", model / "tokenizer.json", MANIFEST)
    train, held = split_prompts(folder)
    weights = identities(cfg, ROOT.parent)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    engine = Engine(ROOT, group="Full", checkpoint=weights["Loop"])
    try:
        layers = [m for m in engine.model.modules() if isinstance(m, LoopDeltaDecoder)]
        live = memory(engine.model)
        if live != STORED or [cell.layer_idx for cell in layers] != list(range(0, 32, 4)):
            raise ValueError("Wrong student footprint or coverage")
        inputs = []
        for i, prompts in enumerate((train, held), 1):
            inputs.append(collect(engine, prompts, layers, PLAN["width"]))
            emit(
                "probe_progress",
                step=i,
                model="Loop",
                phase="inputs",
                examples=len(prompts),
                tokens=sum(map(len, prompts)),
            )
        rows = []
        for j, (a, b) in enumerate(zip(*inputs, strict=True)):
            record = measure(a, b)
            rows.append(dict(group=j, **record))
            emit(
                "probe_progress",
                step=3 + j,
                model="Loop",
                phase="estimate",
                examples=len(b),
                group=j,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                **{"error_" + k: v for k, v in record["held"]["ratios"].items()},
            )
        count = sum(bool(r["eligible"]) for r in rows)
        report = dict(
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            weight_bytes=live,
            rows=rows,
            eligible_groups=count,
            peak_bytes=torch.cuda.max_memory_allocated(),
            plan=PLAN,
        )
        atomic_json(ROOT / "runs/probe-results.json", report)
        emit("probe_complete", step=10, models=1, examples=128, eligible_groups=count)
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    tracking.start("mix-probe")
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
