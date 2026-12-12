"""A short, sealed WRR intervention prior to an otherwise unchanged GRPO study."""

import gc
import json
import math
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from occ_distill.runtime import tracking
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.paths import ROOT
from occ_distill.runtime.events import emit
from occ_distill.data.warm_pairs import select, describe
from occ_distill.data.holdout_guard import verify_inputs
from occ_distill.training.policy_probe import (
    read,
    evaluate,
    load_tasks,
    write_check,
    check_parent,
    choose_params,
    new_training_model,
)


def pack(records, width, pad_id, split, device):
    if not records or split not in ("train", "validation"):
        raise ValueError("Missing or invalid batch")
    lengths = [len(r["ids"]) for r in records]
    ids = torch.full((len(records), width), pad_id, dtype=torch.long)
    roles = torch.zeros_like(ids)
    for i, (n, record) in enumerate(zip(lengths, records, strict=True)):
        if (
            n > width
            or n < 3
            or len(record["roles"]) != n
            or record["split"] != split
            or record["roles"][0] != 0
            or record["roles"][-1] != 1
            or 3 not in record["roles"]
            or not set(record["roles"]).issubset({0, 1, 2, 3})
        ):
            raise ValueError("Incompatible prompt or mask")
        ids[i, :n] = torch.tensor(record["ids"])
        roles[i, :n] = torch.tensor(record["roles"])
    return ids.to(device), roles.to(device), torch.tensor(lengths, device=device)


def score(features, weight, ids, roles, chunk):
    """Align h[t-1] to token t. The full prompt remains in the computation graph."""
    chosen = roles[:, 1:] > 0
    inputs = features[:, :-1][chosen]
    targets = ids[:, 1:][chosen]
    losses, correct = [], []
    for h, y in zip(inputs.split(chunk), targets.split(chunk), strict=True):
        logits = F.linear(h.to(weight.dtype), weight).float()
        losses.append(F.cross_entropy(logits, y, reduction="none"))
        correct.append(logits.detach().argmax(-1) == y)
    return torch.cat(losses), torch.cat(correct), roles[:, 1:][chosen]


def objective(losses, role, bonus):
    weights = 1.0 + bonus * (role == 2).float()
    return torch.sum(losses * weights) / torch.sum(weights)


def metrics(losses, correct, role):
    parts = {"response": role > 0, "trace_digit": role == 2, "final": role == 3, "other": role == 1}
    out = {}
    for name, mask in parts.items():
        n = int(mask.sum())
        out[name + "_tokens"] = n
        if n:
            out[name + "_ce"] = float(losses.detach()[mask].mean())
            out[name + "_acc"] = float(correct[mask].float().mean())
    return out


def batch(model, records, pad_id, split, cfg):
    from occ_distill.models.blocks import State, block_forward, masks_and_rope

    ids, roles, lengths = pack(
        records, cfg["padded_tokens"], pad_id, split, model.embed_tokens.weight.device
    )
    state = State()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
        hidden, valid, mask, rope = masks_and_rope(model, ids, lengths, 0)
        for block in model.layers:
            hidden = block_forward(block, hidden, state, valid, mask, rope)
        h = model.norm(hidden)
    return score(h, model.embed_tokens.weight, ids, roles, cfg["logit_chunk"])


def batches(data, width):
    for i in range(0, len(data), width):
        yield data[i : i + width]


@torch.no_grad()
def validate(model, data, pad_id, cfg, step):
    values = [batch(model, rows, pad_id, "validation", cfg) for rows in batches(data, cfg["batch"])]
    result = metrics(*(torch.cat(xs) for xs in zip(*values, strict=True)))
    if not all(math.isfinite(x) for x in result.values()):
        raise RuntimeError("Non-finite held-out result")
    emit("warm_dev", step=step, **result)
    return result


def learning_rate(cfg, step):
    k = cfg["warmup_steps"]
    if not 0 < k < cfg["steps"] or not 1 <= step <= cfg["steps"]:
        raise ValueError("Invalid warm-up schedule")
    if step <= k:
        return cfg["lr"] * (step / k)
    return cfg["lr"] * (0.6 + 0.4 * math.cos(math.pi * (step - k) / (cfg["steps"] - k)))


def train(checkpoint, profile, data, pad_id):
    model, params = new_training_model(checkpoint, profile)
    for p in params.values():
        p.requires_grad_(True)
    if {p for p in model.parameters() if p.requires_grad} != set(params.values()):
        raise ValueError("Undeclared trainable weights")
    cfg = profile["warm_start"]
    opt = torch.optim.AdamW(params.values(), lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=0)
    dev = [validate(model, data["validation"], pad_id, cfg, 0)]
    for step, records in enumerate(batches(data["train"], cfg["batch"]), 1):
        lr = learning_rate(cfg, step)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        losses, correct, role = batch(model, records, pad_id, "train", cfg)
        loss = objective(losses, role, cfg["digit_bonus"])
        loss.backward()
        if any(p.grad is None for p in params.values()):
            raise RuntimeError("Disconnected gradient")
        norm = torch.nn.utils.clip_grad_norm_(
            list(params.values()), cfg["gradient_clip"], error_if_nonfinite=True
        )
        if float(norm) <= 0 or not torch.isfinite(loss):
            raise RuntimeError("Invalid supervised update")
        opt.step()
        emit(
            "warm_train",
            step=step,
            examples=step * cfg["batch"],
            lr=lr,
            loss=float(loss.detach()),
            gradient_norm=float(norm),
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            **metrics(losses, correct, role),
        )
        if step % cfg["dev_every"] == 0 or step == cfg["steps"]:
            dev.append(validate(model, data["validation"], pad_id, cfg, step))
    if step != cfg["steps"] or not all(torch.isfinite(p).all() for p in params.values()):
        raise RuntimeError("Incomplete or corrupt warm-up")
    info = write_check(ROOT / "checkpoints/warmup", checkpoint, params, step, step, profile)
    return info, dev


def derive(profile, info, folder):
    if (
        info["step"] != profile["warm_start"]["steps"]
        or info["updates"] != info["step"]
        or info["parent_sha256"] != profile["checkpoint_sha256"]
        or min(info["changed_bfloat16"].values()) <= 0
    ):
        raise ValueError("Invalid supervised parent")
    cfg = {k: v for k, v in profile.items() if k != "warm_start"}
    cfg.update(
        checkpoint_sha256=info["training_sha256"],
        selection_sha256=sha256(folder / "channel-selection.json"),
        parent_step=info["step"],
    )
    check_parent(folder, cfg)
    return cfg


def verify_warm(root, policy, splits, manifest):
    """Reconstruct the read-only plan, the LR curve, and the checkpoint chain."""
    from tokenizers import Tokenizer

    runs = root / "runs"
    profile = read(runs / "warm-config.json")
    cfg = profile["warm_start"]
    info = read(runs / "warm-result.json")
    parent = root / "checkpoints/warmup"
    if (
        read(parent / "manifest.json") != info["checkpoint"]
        or derive(profile, info["checkpoint"], parent) != policy
    ):
        raise ValueError("Invalid warm-up to policy hand-off")
    model_path = Path((runs / "model-path.txt").read_text().strip())
    tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    plan = describe(select(root / "data", manifest, tokenizer, splits, cfg))
    if plan != read(runs / "warm-plan.json") or any(
        plan[k]["plan_sha256"] != cfg["plans"][k] for k in ("train", "validation")
    ):
        raise ValueError("Warm-up plan cannot be replayed")
    with (runs / "current/events.jsonl").open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    train_rows = [e for e in rows if e["kind"] == "warm_train"]
    dev_rows = [e for e in rows if e["kind"] == "warm_dev"]
    if (
        len(train_rows) != cfg["steps"]
        or [e["step"] for e in dev_rows]
        != [i for i in range(cfg["steps"] + 1) if i % cfg["dev_every"] == 0 or i == cfg["steps"]]
        or len(info["dev"]) != len(dev_rows)
    ):
        raise ValueError("Missing supervised losses")
    for i, r in enumerate(train_rows, 1):
        if (
            r["step"] != i
            or r["examples"] != i * cfg["batch"]
            or r["lr"] != learning_rate(cfg, i)
            or not 0 < r["gradient_norm"] < math.inf
            or not 0 <= r["loss"] < math.inf
        ):
            raise ValueError("Invalid supervised updates")
    for row, expected in zip(dev_rows, info["dev"], strict=True):
        if {k: v for k, v in row.items() if k not in ("kind", "step", "time")} != expected:
            raise ValueError("Inconsistent supervised evaluation")
    for role, key in [("1", "other_tokens"), ("2", "trace_digit_tokens"), ("3", "final_tokens")]:
        if sum(e.get(key, 0) for e in train_rows) != plan["train"]["roles"][role] or any(
            e[key] != plan["validation"]["roles"][role] for e in dev_rows
        ):
            raise ValueError("Supervised token counts do not match")
    return info["cold"]


def main():
    from tokenizers import Tokenizer

    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    profile = read(args.profile)
    cfg = profile["warm_start"]
    check_parent(args.checkpoint, profile)
    runs = ROOT / "runs"
    folder = ROOT / "data"
    model_path = Path((runs / "model-path.txt").read_text().strip())
    source_identity(model_path, profile)
    manifest = verify_inputs(
        folder, folder / "evaluation", model_path / "tokenizer.json", profile["manifest_sha256"]
    )
    splits = load_tasks(folder, manifest)
    data = select(
        folder, manifest, Tokenizer.from_file(str(model_path / "tokenizer.json")), splits, cfg
    )
    plan = describe(data)
    if any(v["plan_sha256"] != cfg["plans"][k] for k, v in plan.items()):
        raise ValueError("Supervised allocation changed")
    atomic_json(runs / "warm-plan.json", plan)
    dev = sorted(
        splits["policy_dev"], key=lambda t: (t["kind"] != "math", len(t["prompt"]), t["id"])
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    torch.manual_seed(profile["seed"])
    engine = Engine(ROOT, group="Full", checkpoint=args.checkpoint)
    cold = evaluate(engine, tokenizer, dev, profile, "cold", 0)
    engine.close()
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(cfg["seed"])
    info, heldout = train(args.checkpoint, profile, data, tokenizer.pad_token_id)
    gc.collect()
    torch.cuda.empty_cache()
    folder = ROOT / "checkpoints/warmup"
    policy = derive(profile, info, folder)
    restored = Engine(ROOT, group="Full", checkpoint=folder)
    exported = torch.load(folder / "training.pt", map_location="cpu", mmap=True, weights_only=True)[
        "groups"
    ]
    for key, p in choose_params(restored.model, policy).items():
        if not torch.equal(p.detach().cpu(), exported[key].to(p.dtype)):
            raise RuntimeError("Reloaded supervised policy differs from exported weights")
    restored.close()
    atomic_json(runs / "warm-result.json", {"cold": cold, "dev": heldout, "checkpoint": info})
    atomic_json(runs / "rl-config.json", policy)
    emit(
        "warm_complete",
        step=cfg["steps"],
        changed_bfloat16=sum(info["changed_bfloat16"].values()),
        dev_response_ce=heldout[-1]["response_ce"],
        dev_digit_ce=heldout[-1]["trace_digit_ce"],
    )


if __name__ == "__main__":
    tracking.start("policy-warmup")
    try:
        main()
    finally:
        tracking.finish()
