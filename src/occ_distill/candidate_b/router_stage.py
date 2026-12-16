"""Persistent counterfactual collection, router fit, calibration and sealed tests."""

import base64

import numpy as np

import torch
from safetensors.torch import load_file

from .model import budget
from .train import progress
from .engine import measure
from .packing import descriptor, save_tensors, validate_size
from .routing import (
    RISK_KEYS,
    Prefix,
    Router,
    fit,
    select,
    targets,
    calibrate,
    summarize,
    candidates,
    label_schedule,
)
from .protocol import MASKS, read, fingerprint
from .artifacts import atomic


@torch.inference_mode()
def stem_features(student, rotary, ids, chunk):
    """Only prefill of the two invariant groups. The suffix is never materialized here."""
    from occ_distill.models.blocks import State

    device = student.embedding.weight.device
    request = torch.as_tensor(np.asarray(ids, dtype=np.int64), device=device).unsqueeze(0)
    state = State()
    prefix = Prefix(request.size(1))
    for left in range(0, request.size(1), chunk):
        part = request[:, left : left + chunk]
        pos = torch.arange(left, left + part.size(1), device=device)
        valid = torch.ones_like(part, dtype=torch.bool)
        mask = (pos[:, None] >= torch.arange(left + part.size(1), device=device))[None, None]
        h = student.embedding(part)
        rope = rotary(h, pos[None, None].expand(3, 1, -1))
        prefix.add(student(part, valid, mask, rope, state, (), stem_only=True))
    return prefix.value()


def encode_feature(x):
    return base64.b64encode(x.detach().cpu().numpy().astype("<f4").tobytes()).decode()


def decode_feature(x):
    v = torch.from_numpy(np.frombuffer(base64.b64decode(x, validate=True), dtype="<f4").copy())
    if v.shape != (5121,) or not torch.isfinite(v).all():
        raise ValueError("corrupt router features")
    return v


def observations(root, teacher, student, corpus, c, split, binding, *, router=None, policy=None):
    units = corpus.units[split]
    schedule = label_schedule(units, c) if split == "router_fit" else None
    if (schedule is None) != (router is not None):
        raise ValueError("use only router_fit for label construction")
    folder = root / "runs/routing" / split
    rows = []
    for j, u in enumerate(units, 1):
        record = u["rows"][0]
        file = folder / f"{j:04d}.json"
        if file.exists():
            stored = read(file)
            payload = stored["payload"]
            if (
                stored["sha"] != fingerprint(payload)
                or payload["binding"] != binding
                or payload["request"] != record["sha"]
            ):
                raise ValueError("wrong route observation")
        else:
            if schedule is not None:
                offers = []
                masks = schedule[j - 1]
            else:
                tokens = corpus.tokens(record)[: record["a"][0][0]]
                feature = stem_features(student, teacher.rotary_emb, tokens, c["eval_chunk"])
                offers = candidates(router, feature)
                if split == "calibration":
                    masks = [(), *(o["mask"] for o in offers)]
                elif split in ("dev", "independent") and policy is not None:
                    # Forced 23, 22, 21 are diagnostics and never retune the policy.
                    masks = list(
                        dict.fromkeys([(), select(offers, policy), *(o["mask"] for o in offers)])
                    )
                else:
                    raise ValueError("missing held-out policy")
            x, costs = measure(teacher, student, corpus, u, c, masks)
            payload = dict(
                binding=binding,
                request=record["sha"],
                features=encode_feature(x),
                offers=offers,
                costs=[(MASKS.index(m), d) for m, d in costs.items()],
            )
            atomic(file, dict(payload=payload, sha=fingerprint(payload)))
        costs = {MASKS[k]: v for k, v in payload["costs"]}
        if schedule is not None and tuple(costs) != schedule[j - 1]:
            raise ValueError("changed label schedule")
        rows.append((u["domain"], payload["offers"], costs, decode_feature(payload["features"])))
        if j % 40 == 0:
            progress(root, split, j, len(units))
    return rows


def run_router(root, c, teacher, student, corpus, export, exp):
    out = root / "exports"
    fit_receipt = out / "fit.json"
    binding = fingerprint(export)
    dst = out / "router.safetensors"
    if fit_receipt.exists():
        done = read(fit_receipt)
        if done["student"] != binding or done["router"] != descriptor(dst):
            raise ValueError("router receipt mismatch")
        router = Router().bfloat16()
        router.load_state_dict(load_file(dst), strict=True)
        router.eval().requires_grad_(False)
    else:
        data = observations(root, teacher, student, corpus, c, "router_fit", binding)
        x = torch.stack([v[3] for v in data])
        y, visible, labels = [
            torch.stack(v) for v in zip(*(targets(d[2], c) for d in data), strict=True)
        ]

        def logger(epoch, loss):
            exp.log_metrics(
                {"router/epoch": epoch, "router/loss": loss}, step=c["steps"], epoch=epoch
            )

        router = fit(x, y, visible, labels, c, logger)
        file = save_tensors(router.state_dict(), dst, budget()["router"])
        done = dict(
            student=binding,
            router=file,
            requests=len(x),
            trajectories=int(visible.sum()),
            target_histogram=labels.bincount(minlength=4).tolist(),
        )
        atomic(fit_receipt, done)
        del x, y, visible, labels, data
    size = validate_size(export["packed"], done["router"])
    calibration = out / "calibration.json"
    route_id = fingerprint(done)
    if not calibration.exists():
        rows = observations(
            root, teacher, student, corpus, c, "calibration", route_id, router=router
        )
        calibration_data = calibrate([r[:3] for r in rows], c)
        atomic(calibration, dict(binding=route_id, **calibration_data))
    decision = read(calibration)
    if decision["binding"] != route_id or not decision["selected"]["safe"]:
        raise ValueError("invalid decision")
    policy = decision["selected"]["policy"]
    locked = dict(
        student=export,
        router=done["router"],
        policy=policy,
        bytes=size,
        calibration_sha=fingerprint(decision),
    )
    policy_path = out / "policy.json"
    if policy_path.exists() and read(policy_path) != locked:
        raise ValueError("cannot change a locked policy")
    atomic(policy_path, locked)
    exp.log_metrics(
        {
            "router/calibration_visits": decision["selected"]["mean_visits"],
            "weights/packed_tensor_bytes": size["tensor_bytes"],
        },
        step=c["steps"],
    )
    for split in ("dev", "independent"):
        rows = observations(
            root,
            teacher,
            student,
            corpus,
            c,
            split,
            fingerprint(locked),
            router=router,
            policy=policy,
        )
        measured = summarize([r[:3] for r in rows], policy, c)
        # Report all forced trajectories independently of the selected policy.
        forced = {}
        for n in range(4):
            items = [v for _, _, costs, _ in rows for m, v in costs.items() if len(m) == n]
            if items:
                forced[str(24 - n)] = {k: sum(x[k] for x in items) / len(items) for k in RISK_KEYS}
                forced[str(24 - n)]["count"] = len(items)
        atomic(
            root / "runs" / (split + ".json"),
            dict(binding=fingerprint(locked), selected=measured, forced=forced),
        )
        exp.log_metrics(
            {
                f"router/{split}/visits": measured["mean_visits"],
                **{f"router/{split}/delta_{k}": v for k, v in measured["delta"]["all"].items()},
            },
            step=c["steps"],
        )
    return locked
