"""Audit only the rounding of an answer logit, never use it for model selection."""

import gc
import hashlib
import argparse
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.evaluation import unseen_probe, frozen_student
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.data.unseen_pairs import SUITES
from occ_distill.evaluation.paired_reasoning import read

NAMES = ("OCC", "Loop", "Core", "Packed")
FILE = "cd0c4a919b0345dc1c4f0c7f99bc6ff343af8b5c2ad74ef051a8034aa6a84faa"


def validate(cfg):
    unseen_probe.validate(cfg)
    plans = cfg["projection"]
    if tuple(plans) != NAMES or cfg["answers"] != FILE:
        raise ValueError("Unpinned final projection diagnostic")
    if plans["OCC"] is not None or plans["Loop"] is not None:
        raise ValueError("Changed baseline")
    for key, n in [("Core", 29), ("Packed", 44)]:
        frozen_student.validate_parent(dict(cfg, frozen=plans[key]))
        if plans[key]["origin"] != n:
            raise ValueError("Unexpected arm")
    a, b = [plans[k]["receipt"] for k in ("Core", "Packed")]
    if (a["core_sha256"], a["offsets_sha256"], a["layout"], a["after"]) != (
        b["baseline"],
        b["offsets"],
        b["layout"],
        b["before"],
    ):
        raise ValueError("Core differs between projections")


def preflight(cfg, series):
    validate(cfg)
    for name in NAMES[2:]:
        frozen_student.source_profile(dict(cfg, frozen=cfg["projection"][name]), series)
    source = series / "annekov_sid_noise_test_44/runs/evaluation/OCC/tinyMMLU.json"
    frozen_student.verified(source, FILE)
    return source


def questions(rows, encode):
    bank = []
    labels = [encode(" " + s) for s in "ABCD"]
    if any(len(x) != 1 for x in labels) or len({x[0] for x in labels}) != 4:
        raise ValueError("Expected 4 distinct tokens")
    for i, row in enumerate(rows):
        doc = row["details"]
        prompts = doc["arguments"]
        text = prompts[0][0]
        if (
            row["id"] != i
            or doc["doc_id"] != i
            or text.rstrip() != text
            or prompts != [[text, " " + s] for s in "ABCD"]
            or hashlib.sha256(text.encode()).hexdigest() != doc["prompt_hash"]
        ):
            raise ValueError("Changed MMLU prompt")
        ids = encode(text)
        if not ids or any(
            encode(text + end) != ids + label
            for (_, end), label in zip(prompts, labels, strict=True)
        ):
            raise ValueError("Expected a single-token completion")
        bank.append(dict(id=i, prompt_hash=doc["prompt_hash"], ids=ids))
    if len(bank) != 100 or len({x["prompt_hash"] for x in bank}) != 100:
        raise ValueError("Incomplete likelihood suite")
    return bank, [x[0] for x in labels]


@torch.inference_mode()
def project(hidden, rows, observed):
    if (
        hidden.ndim != 2
        or rows.ndim != 2
        or hidden.shape[1] != rows.shape[1]
        or not hidden.numel()
        or rows.shape[0] not in (2, 4, 5)
        or observed.shape != (len(hidden), len(rows))
        or any(
            t.dtype != torch.bfloat16 or not torch.isfinite(t).all()
            for t in (hidden, rows, observed)
        )
    ):
        raise ValueError("Invalid BF16 projection")
    exact = hidden.cpu().double() @ rows.cpu().double().T
    if not torch.isfinite(exact).all():
        raise ValueError("Overflow in reference")
    return exact, exact.bfloat16().double()


def counts(data):
    def top(row):
        return row.index(max(row))

    same = sum(r["native"] == r["cast"] for r in data)
    ties = sum(r["native"].count(max(r["native"])) > 1 for r in data)
    flips = sum(top(r["native"]) != top(r["double"]) for r in data)
    return dict(examples=len(data), tied=ties, flips=flips, recast_match=same)


@torch.inference_mode()
def one_batch(engine, items, labels, pad, *, repeat):
    last = []

    def capture(_layer, _args, value):
        last[:] = [value[:, -1].detach().contiguous()]

    prompts = [r["ids"] for r in items for _ in range(repeat)]
    handle = engine.model.norm.register_forward_hook(capture)
    try:
        logits = engine.prefill(prompts, 1, pad)
    finally:
        handle.remove()
    (hidden,) = last
    ids = torch.tensor(labels, dtype=torch.long, device=logits.device)
    native = logits.index_select(1, ids)
    table = engine.model.embed_tokens(ids)
    reference, cast = project(hidden, table, native)
    z = logits.float().logsumexp(-1)
    if not torch.isfinite(z).all() or len(hidden) != len(prompts):
        raise ValueError("Nonfinite output or inconsistent rows")
    logp = (native.float() - z[:, None]).tolist()
    data = []

    def equal(t, a, b):
        return torch.equal(t[a:b], t[a : a + 1].expand_as(t[a:b]))

    for i, example in enumerate(items):
        a, b = i * repeat, (i + 1) * repeat
        item = {k: example[k] for k in ("id", "prompt_hash", "view") if k in example}
        observed = logp[a] if repeat == 1 else [logp[a + k][k] for k in range(repeat)]
        data.append(
            dict(
                **item,
                native=native[a].tolist(),
                double=reference[a].tolist(),
                cast=cast[a].tolist(),
                logp=observed,
                duplicate=all(equal(t, a, b) for t in (hidden, native, z)),
            )
        )
    return data


def evaluate(engine, rows, labels, suite, pad):
    if (
        engine.prefill_tokens != 256
        or engine.prefill_layout != "standard"
        or engine.cache_quantum != 2048
    ):
        raise ValueError("Not the paired scoring engine")
    result = []
    if suite == "tinyMMLU":
        if len(rows) != 100 or len(labels) != 4:
            raise ValueError("Incomplete likelihood batch")
        bank = sorted(rows, key=lambda x: len(x["ids"]))
        for i in range(0, len(bank), 4):
            result.extend(one_batch(engine, bank[i : i + 4], labels, pad, repeat=4))
        result.sort(key=lambda r: r["id"])
    else:
        if suite not in SUITES or len(rows) != 256 or len(labels) != (2 if suite == "BoolQ" else 5):
            raise ValueError("Incomplete A batch")
        for view in range(2):
            sub = rows[view::2]
            for i in range(0, len(sub), 16):
                result.extend(one_batch(engine, sub[i : i + 16], labels, pad, repeat=1))
        result.sort(key=lambda r: (r["id"], r["view"]))
    if [(r["id"], r["prompt_hash"]) for r in result] != [(r["id"], r["prompt_hash"]) for r in rows]:
        raise ValueError("Changed evaluation order")
    return dict(records=result, labels=labels, summary=counts(result))


def run(cfg):
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files

    source = preflight(cfg, ROOT.parent)
    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, cfg)
    verify_evaluation_files(cfg)
    folder, _ = unseen_probe.checkpoints(cfg, ROOT.parent)
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(8)
    tk = AutoTokenizer.from_pretrained(model, local_files_only=True)
    records = unseen_probe.inputs(cfg, ROOT.parent, model, tk)
    mmlu, letters = questions(
        read(source)["records"], lambda txt: tk.encode(txt, add_special_tokens=False)
    )
    tasks = {"tinyMMLU": (mmlu, letters)}
    for suite, count in zip(SUITES, (2, 5), strict=True):
        tasks[suite] = (
            [r for r in records if r["dataset"] == suite],
            cfg["unseen"]["labels"][:count],
        )
    results = {}
    step = 0
    for name in NAMES:
        torch.manual_seed(cfg["seed"])
        engine = Engine(ROOT) if name == "OCC" else Engine(ROOT, group="Full", checkpoint=folder)
        try:
            plan = cfg["projection"][name]
            if plan is not None:
                frozen_student.replay(engine.model, dict(cfg, frozen=plan))
            gc.collect()
            torch.cuda.empty_cache()
            scores = {}
            for suite, (rows, labels) in tasks.items():
                stat = evaluate(engine, rows, labels, suite, tk.pad_token_id)
                scores[suite] = stat
                step += 1
                emit("probe_progress", step=step, model=name, suite=suite, **stat["summary"])
            results[name] = scores
        finally:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
    atomic_json(
        ROOT / "runs/probe-results.json",
        dict(models=results, gpu=torch.cuda.get_device_name(), projection=cfg["projection"]),
    )
    emit("probe_complete", step=step, examples=len(NAMES) * 612, models=len(NAMES))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    tracking.start("rounding-probe")
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
