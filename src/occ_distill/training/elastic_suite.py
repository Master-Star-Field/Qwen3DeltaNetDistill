"""Pinned train + confirmation splits, bounded retention, and shared trial entrypoint."""

import math
import time
import hashlib
import argparse
from pathlib import Path
from statistics import mean
from collections import defaultdict

import torch

from occ_distill.runtime import tracking
from occ_distill.training import network
from occ_distill.training import rank_probe as probe
from occ_distill.training import group_probe as base
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.data.disjoint_eval import separate
from occ_distill.models.elastic_routes import CASES

FAMILIES = tuple(CASES)[:5] + ("transport", "private", "refine", "basis") + tuple(CASES)[5:]
CORPUS = "b977816a512d12027b2c7c2dbe15a3f774208904bc6328fce83270e9913e3110"
PARENT = "5e79f84c1cf526f2e80cc98f22e0c58c491a847090de390448bb85257c5817cb"
STEPS = 8202
TOKENS = 9223234
SEED = 8123


def validate(cfg):
    trial = cfg["elastic"]
    case = trial["mode"]
    if (
        case not in FAMILIES
        or trial["number"] != 95 + FAMILIES.index(case)
        or cfg["manifest_sha256"] != CORPUS
        or cfg["subset_probe"]["sources"]["all"]["training.pt"] != PARENT
        or cfg["budget"] != {"train": [STEPS, TOKENS], "validation": [144, 258709]}
        or cfg["validate_steps"] != [512, 2048, 4096, 6144, STEPS]
        or cfg["active_groups"] != list(range(8))
        or trial["seed"] != SEED
        or trial["kl_margin"] != 0.02
        or trial["ce_margin"] != 0.01
        or cfg["chunk_tokens"] != 512
        or cfg["global_gradient_chunks"] != 1
        or cfg["temperature"] != 1
        or cfg["ce_weight"]
        or trial["calibration"] != 160
        or trial["state_rank"] != 32
    ):
        raise ValueError("Unexpected elastic trial")
    return case


def stratified(records, n, seed):
    pools = defaultdict(list)
    for r in records:
        pools[r["recovery_domain"]].append(r)

    def score(r):
        return hashlib.sha256(f"{seed}/{r['record_id']}".encode()).digest()

    for rows in pools.values():
        rows.sort(key=score, reverse=True)
    out = []
    while len(out) < n:
        prev = len(out)
        for k in sorted(pools):
            if pools[k] and len(out) < n:
                out.append(pools[k].pop())
        if prev == len(out):
            raise ValueError("Insufficient independent samples")
    return out


def prefix(rows, limit=512):
    return [dict(r, ids=r["ids"][:limit], assistant=r["assistant"][:limit]) for r in rows]


def prepare(cfg):
    from occ_distill.data.prepare import load_records
    from occ_distill.models.blocks import load_teacher

    path = Path((ROOT / "runs/model-path.txt").read_text().strip())
    manifest = base.verify_inputs(
        ROOT / "data", ROOT / "data/evaluation", path / "tokenizer.json", cfg["manifest_sha256"]
    )
    base.check_profile(cfg, manifest)
    base.verify_evaluation_files(cfg)
    base.check_space(32)
    train, dev = load_records("train"), load_records("validation")
    if len({r["record_id"] for r in train + dev}) != STEPS + 144 or not all(separate(train, dev)):
        raise ValueError("Invalid train/dev separation")
    # The router may only observe prediction-free prompts. Keep full answers for labels.
    candidates = [
        r
        for r in train
        if any(r["assistant"]) and r["assistant"].index(True) >= 16 and len(r["ids"]) <= 8192
    ]
    calibration = stratified(candidates, 160, SEED + 7)
    if any(not any(r["assistant"]) or r["assistant"].index(True) < 16 for r in dev):
        raise ValueError("Incomplete prompt boundaries")
    atomic_json(ROOT / "runs/probe-config.json", cfg)
    emit("elastic_inputs", step=0, train=len(train), dev=len(dev), calibration=len(calibration))
    base.source_identity(path, cfg)
    torch.manual_seed(SEED)
    torch.set_num_threads(8)
    teacher, _ = load_teacher(ROOT)
    if any(p.requires_grad for p in teacher.parameters()):
        raise RuntimeError("Teacher must be frozen")
    return teacher, train, dev, calibration


def pack(values):
    keys = ("kl", "ce", "hidden_nmse")
    if not values or not all(math.isfinite(x[k]) for x in values for k in keys):
        raise FloatingPointError("Invalid confirmation")
    return dict(scores={k: mean(r[k] for r in values) for k in keys}, rows=values)


def save(module, case, extra=None):
    """Only final trained tensors. Frozen data is restored from pinned source weights."""
    base.check_space(16)
    out = ROOT / "checkpoints" / case
    out.mkdir(parents=True, exist_ok=False)
    state = {
        n: p.detach().to(device="cpu", dtype=torch.bfloat16)
        for n, p in module.named_parameters()
        if p.requires_grad
    }
    if not state:
        raise ValueError("No trainable parameters")
    tmp = out / "model.pt.partial"
    torch.save({"trained": state, "extras": extra or {}}, tmp)
    target = out / "model.pt"
    tmp.replace(target)
    digest = sha256(target)
    atomic_json(
        out / "config.json",
        dict(
            tag=case,
            step=STEPS,
            trained_elements=sum(v.numel() for v in state.values()),
            frozen_source="teacher" if case.endswith("_c") else PARENT,
            sha256=digest,
            format="bf16-trainable-v1",
        ),
    )
    (out / "READY").write_text("ok\n")
    return target.stat().st_size


def steps(train):
    for step, index in enumerate(probe.order(len(train), 0, 8031), 1):
        if step % 256 == 1:
            base.check_space(16)
        ratio = min(1.0, step / 128) * (0.55 + 0.45 * math.cos(math.pi * step / STEPS))
        yield step, train[index], ratio


def chunks(teacher, r):
    return network.teacher_cache(teacher, [r], 512, global_only=True)[0]


def output_name(number, attempt=1):
    if not 95 <= number <= 105 or attempt not in (1, 2):
        raise ValueError("Unknown elastic run or attempt")
    return f"annekov_sid_noise_test_{number}" + ("-r2" if attempt == 2 else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--attempt", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    cfg = base.read(args.profile)
    case = validate(cfg)
    if ROOT.name != output_name(cfg["elastic"]["number"], args.attempt):
        raise ValueError("Profile and allocated worker do not match")
    tracking.start("elastic-" + case)
    try:
        started = time.monotonic()
        teacher, train, dev, cal = prepare(cfg)
        record = dict(
            results={},
            case=case,
            gpu=torch.cuda.get_device_name(),
            record_ids=[r["record_id"] for r in dev],
            sample=dict(
                records=[dict(record_id=r["record_id"], domain=r["recovery_domain"]) for r in cal]
            ),
            dev_tokens=sum(len(r["ids"]) for r in dev),
            data=CORPUS,
        )
        if case in CASES:
            from occ_distill.training.elastic_depth import run
        else:
            from occ_distill.training.elastic_memory import run
        total = run(teacher, train, dev, cal, cfg, case, record)
        if (
            total != TOKENS
            or "checkpoint_bytes" not in record
            or str(STEPS) not in record["results"]
        ):
            raise RuntimeError("Incomplete training or confirmation")
        record["seconds"] = time.monotonic() - started
        atomic_json(ROOT / "runs/probe-results.json", record)
        emit(
            "probe_complete",
            step=STEPS,
            examples=len(dev),
            tokens_seen=total,
            seconds=record["seconds"],
            checkpoint_bytes=record["checkpoint_bytes"],
        )
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
