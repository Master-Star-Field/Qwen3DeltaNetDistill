"""Matched teacher distillation controls for recovering question-conditioned predictions."""

import gc
import json
import math
import argparse
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from occ_distill.runtime import tracking
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.paths import ROOT
from occ_distill.runtime.events import emit
from occ_distill.data.holdout_guard import digest
from occ_distill.data.condition_pairs import encode, verify, candidates
from occ_distill.data.diagnostic_pairs import verify_pairs, summarize_pairs
from occ_distill.training.policy_probe import (
    read,
    write_check,
    check_parent,
    choose_params,
    new_training_model,
)
from occ_distill.training.condition_loss import readout, objective
from occ_distill.evaluation.paired_reasoning import prompts, action_ids, measure_pairs

ARMS = {"matched": 0.0, "conditioned": 0.5}


def replay(cfg, tokenizer):
    meta = cfg["condition"]
    if (
        cfg["variant"] != "wrr"
        or cfg["steps"] != 128
        or cfg["batch"] != 8
        or cfg["update_groups"] != [6, 7]
        or cfg["parent_step"] != 454
        or cfg["lr"] != 1e-5
        or cfg["gradient_clip"] != 0.5
        or meta["threshold"] != 0.8
        or meta["tokenizer_sha256"] != cfg["tokenizer_sha256"]
        or meta["seed"] != 16193
        or cfg["width"] != 112
    ):
        raise ValueError("Unexpected comparison plan")
    result = {}
    used = set()
    for split, n in [("train", 1024), ("validation", 128)]:
        lock = meta["splits"][split]
        data = candidates(split, n, meta["seed"])
        keys = verify(data, split, n)
        rows = encode(data, tokenizer)
        lengths = [len(ids) for row in rows for ids in row["ids"]]
        if (
            lock["worlds_sha256"] != digest(data)
            or lock["tokens_sha256"] != digest(rows)
            or lock["tokens"] != sum(lengths)
            or lock["maximum"] != max(lengths)
            or lock["count"] != n
            or max(lengths) > cfg["width"]
            or used.intersection(keys)
            or n % cfg["batch"]
        ):
            raise ValueError("Registered data plan was modified")
        used.update(keys)
        result[split] = rows
    return result


def pack(groups, pad, width, device):
    if not groups or any(len(row["ids"]) != 4 for row in groups):
        raise ValueError("Incomplete paired batch")
    values = [seq for row in groups for seq in row["ids"]]
    lengths = [len(seq) for seq in values]
    if min(lengths) <= 0 or max(lengths) > width:
        raise ValueError("Input truncation is not allowed")
    ids = [seq + [pad] * (width - len(seq)) for seq in values]
    choices = [row["choices"] for row in groups]
    if any(len(set(pair)) != 2 or len(pair) != 2 for pair in choices):
        raise ValueError("Two distinct tokens per comparison")
    return tuple(torch.tensor(x, device=device, dtype=torch.long) for x in (ids, lengths, choices))


def next_logits(model, batch):
    from occ_distill.models.blocks import State, block_forward, masks_and_rope

    ids, lengths, _ = batch
    state = State()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
        hidden, valid, mask, rope = masks_and_rope(model, ids, lengths, 0)
        for block in model.layers:
            hidden = block_forward(block, hidden, state, valid, mask, rope)
        h = hidden[torch.arange(len(ids), device=ids.device), lengths - 1]
        h = model.norm(h)
    weight = model.embed_tokens.weight
    return F.linear(h.to(weight.dtype), weight).float().reshape(-1, 4, weight.shape[0])


def batches(data, size):
    if len(data) % size:
        raise ValueError("Inconsistent minibatches")
    for start in range(0, len(data), size):
        yield data[start : start + size]


def rate(step):
    if not 1 <= step <= 128:
        raise ValueError("Invalid training step")
    x = min(1.0, step / 8)
    y = 0.6 + 0.4 * math.cos(math.pi * max(0, step - 8) / 120)
    return 1e-5 * x * y


def update(model, params, optimizer, batch, oracle, cfg, step, scale):
    lr = rate(step)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    logits = next_logits(model, batch)
    loss, metrics = objective(logits, oracle, batch[2], scale=scale)
    with torch.no_grad():
        values = readout(logits, batch[2])
    loss.backward()
    if any(p.grad is None for p in params.values()):
        raise RuntimeError("Missing selected gradient")
    norm = torch.nn.utils.clip_grad_norm_(
        list(params.values()), cfg["gradient_clip"], error_if_nonfinite=True
    )
    if not torch.isfinite(loss) or not norm > 0:
        raise ValueError("Invalid learning dynamics")
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {
        **{k: float(v) for k, v in metrics.items()},
        "gradient_norm": float(norm),
        "lr": lr,
        **{k: float(v.mean()) for k, v in values.items()},
    }


@torch.no_grad()
def evaluate(model, dev, pad, cfg, name, step):
    results = []
    for group in batches(dev, cfg["batch"]):
        batch = pack(group, pad, cfg["width"], model.embed_tokens.weight.device)
        raw = next_logits(model, batch)
        values = readout(raw, batch[2])
        for i, row in enumerate(group):
            ids = batch[2][i]
            small = raw[i].index_select(-1, ids)
            results.append(
                dict(
                    id=row["key"],
                    kind=row["kind"],
                    choices=row["choices"],
                    pair_logits=small.tolist(),
                    logz=raw[i].logsumexp(-1).tolist(),
                    predictions=raw[i].argmax(-1).tolist(),
                    metrics={k: float(v[i]) for k, v in values.items()},
                )
            )
    saved = ROOT / f"runs/condition-{name}-{step}.json"
    if saved.exists():
        raise ValueError("Duplicate evaluation")
    atomic_json(saved, results)
    stats = {k: mean(r["metrics"][k] for r in results) for k in results[0]["metrics"]}
    emit("condition-dev/" + name, step=step, **stats)
    return dict(metrics=stats, sha256=sha256(saved))


def make_arm(checkpoint, cfg):
    model, params = new_training_model(checkpoint, cfg)
    for p in params.values():
        p.requires_grad_(True)
    if len(params) != 4 or {p for p in model.parameters() if p.requires_grad} != set(
        params.values()
    ):
        raise ValueError("Unexpected trainable matrices")
    opt = torch.optim.AdamW(params.values(), lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=0)
    return model, params, opt


def train(checkpoint, cfg, dataset, pad):
    from occ_distill.models.blocks import load_teacher

    teacher, _ = load_teacher(ROOT)
    if any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("Unfrozen teacher")
    arms = {k: make_arm(checkpoint, cfg) for k in ARMS}
    first, second = [parts[1] for parts in arms.values()]
    if any(
        not torch.equal(p, second[k]) or p.data_ptr() == second[k].data_ptr()
        for k, p in first.items()
    ):
        raise ValueError("Need equal and independent initial parameters")
    dev = dataset["validation"]
    evaluation = {name: {} for name in ["OCC", "parent", *ARMS]}
    evaluation["OCC"][0] = evaluate(teacher, dev, pad, cfg, "OCC", 0)
    evaluation["parent"][0] = evaluate(arms["matched"][0], dev, pad, cfg, "parent", 0)
    for step, examples in enumerate(batches(dataset["train"], cfg["batch"]), 1):
        batch = pack(examples, pad, cfg["width"], "cuda")
        with torch.no_grad():
            oracle = next_logits(teacher, batch)
        log = {}
        for arm, scale in ARMS.items():
            vals = update(*arms[arm], batch, oracle, cfg, step, scale)
            log.update({arm + "_" + k: v for k, v in vals.items()})
        del oracle
        if step == 1 and any(
            not math.isclose(log["matched_" + k], log["conditioned_" + k], abs_tol=1.0e-5)
            for k in ["ce", "kl", "gate", "penalty"]
        ):
            raise RuntimeError("The arms do not share the same starting prediction")
        emit(
            "probe_progress",
            step=step,
            examples=step * cfg["batch"],
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            **log,
        )
        if step % 32 == 0:
            for name, (model, _, _) in arms.items():
                evaluation[name][step] = evaluate(model, dev, pad, cfg, name, step)
    if step != cfg["steps"]:
        raise ValueError("Incomplete schedule")
    details = {}
    for name, (_, params, _) in arms.items():
        if not all(torch.isfinite(p).all() for p in params.values()):
            raise RuntimeError("Nonfinite parameters")
        details[name] = write_check(
            ROOT / "checkpoints" / name, checkpoint, params, step, step, cfg
        )
    return evaluation, details


def read_probe(folder, cfg):
    if (
        folder.resolve() != folder
        or not folder.is_relative_to(ROOT.parent)
        or sha256(folder / "manifest.json") != cfg["manifest_sha256"]
        or sha256(folder / "probe.jsonl") != cfg["probe_sha256"]
    ):
        raise ValueError("Unverified transfer data")
    manifest = read(folder / "manifest.json")
    if manifest["splits"]["probe"]["sha256"] != cfg["probe_sha256"]:
        raise ValueError("Probe mismatch")
    with (folder / "probe.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    verify_pairs(rows, cfg["worlds"])
    return rows


def transfer(checkpoint, cfg, folder, tokenizer, dataset, info):
    # Evaluate the unrelated A/B questions only after both arms are frozen and saved.
    from occ_distill.evaluation.engine import Engine

    rows = read_probe(folder, cfg)
    encoded = prompts(tokenizer, rows)
    letters = action_ids(tokenizer)
    out = {}
    for name in ("OCC", "parent", *ARMS):
        path = checkpoint if name == "parent" else ROOT / "checkpoints" / name
        if name in ARMS and sha256(path / "training.pt") != info[name]["training_sha256"]:
            raise ValueError("Wrong saved weights")
        engine = Engine(ROOT) if name == "OCC" else Engine(ROOT, group="Full", checkpoint=path)
        try:
            if name in ARMS:
                expected = torch.load(
                    path / "training.pt", map_location="cpu", weights_only=True, mmap=True
                )["groups"]
                for key, p in choose_params(engine.model, cfg).items():
                    if not torch.equal(p.cpu(), expected[key].to(p.dtype)):
                        raise ValueError("Checkpoint did not restore")
                del expected
            results = measure_pairs(engine, rows, encoded, letters, tokenizer.pad_token_id, 16)
        finally:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
        stats = summarize_pairs(results, cfg["worlds"])
        dest = ROOT / "runs" / f"transfer-{name}.json"
        atomic_json(dest, results)
        out[name] = dict(sha256=sha256(dest), stats=stats)
        for kind, values in stats.items():
            emit("condition-probe/" + name + "/" + kind, step=cfg["steps"], **values["mean"])
        if name in ARMS:
            # Reload the float32 trainable weights for the same eager scoring path.
            rebuilt, params = new_training_model(path, cfg)
            replayed = evaluate(
                rebuilt,
                dataset["validation"],
                tokenizer.pad_token_id,
                cfg,
                name + "-restored",
                cfg["steps"],
            )
            out[name]["replay"] = replayed
            del rebuilt, params
            gc.collect()
            torch.cuda.empty_cache()
    return out


def main():
    from tokenizers import Tokenizer

    from transformers import AutoTokenizer

    from occ_distill.training.loop_recovery import source_identity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    args = parser.parse_args()
    cfg = read(args.profile)
    check_parent(args.checkpoint, cfg)
    path = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(path, cfg)
    if sha256(path / "tokenizer.json") != cfg["tokenizer_sha256"]:
        raise ValueError("Tokenizer changed")
    dataset = replay(cfg, Tokenizer.from_file(str(path / "tokenizer.json")))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    atomic_json(ROOT / "runs/probe-config.json", cfg)
    torch.manual_seed(cfg["seed"])
    validation, weights = train(args.checkpoint, cfg, dataset, tokenizer.pad_token_id)
    gc.collect()
    torch.cuda.empty_cache()
    checks = transfer(args.checkpoint, cfg, args.probe, tokenizer, dataset, weights)
    for label in ARMS:
        before = validation[label][cfg["steps"]]["metrics"]
        after = checks[label]["replay"]["metrics"]
        if any(
            not math.isclose(v, after[k], rel_tol=1e-5, abs_tol=2e-6) for k, v in before.items()
        ):
            raise RuntimeError("Unstable checkpoint replay")
    atomic_json(
        ROOT / "runs/probe-results.json",
        dict(models=checks, weights=weights, validation=validation),
    )
    emit(
        "probe_complete",
        step=cfg["steps"],
        models=len(checks),
        examples=cfg["batch"] * cfg["steps"],
    )


if __name__ == "__main__":
    tracking.start("condition-transfer")
    try:
        main()
    finally:
        tracking.finish()
