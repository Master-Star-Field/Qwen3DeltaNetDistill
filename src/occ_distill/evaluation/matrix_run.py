"""Seven arms on common prompts, budgets, gold fingerprints and paired sampling units."""

import gc
import json
import time
import argparse
from pathlib import Path
from collections import Counter

import torch

from occ_distill.runtime import tracking
from occ_distill.evaluation import mlx_text, runtime_trial, batch_delivery, package_transfer
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.events import ROOT, emit
from occ_distill.data.holdout_guard import verify_benchmark
from occ_distill.evaluation.protocol import SUITE_RESULTS, suite_complete
from occ_distill.evaluation.loader_probe import memory
from occ_distill.evaluation.loop_compare import PACKAGE, WEIGHTS
from occ_distill.evaluation.matrix_table import (
    MODELS,
    SCOPES,
    N,
    pair,
    scored,
    checked,
    write_report,
)
from occ_distill.evaluation.matrix_metrics import stamp, render, evaluate
from occ_distill.evaluation.paired_reasoning import read

BUNDLE = "occ-matrix-20261213-r1"
FILES = {
    "assets.json": "10c7e84e10f53b77e515392a93d42274ba2375340d54c1e03a6cc98680adc6e4",
    "matrix-inputs.json": "b9b2ed976f4ad5742745bfc9726852b70115a6c3ff23a9a3ef32dab0e2486ca9",
    "matrix-rubric.json": "5b77d8d27dae82ce94ebf4ba188f41c3a16d85464e4a9d37714f77a5e4f76daa",
    "search-cases-encoded.json": "48d30deafbd51e8fe54ece0131d96924bbea363eac59487489136148d91d7f5a",
}
PROFILE = "38f5610e705cf486e5e67366b3897f3520e9f644e8e56eb60459a07af5565887"
FORMS = {"MLX-BF16": "bf16", "MLX-8": "8bit", "MLX-6": "6bit", "MLX-4": "4bit"}
BUDGET = {
    "gsm8k": (24, 1024, 1319),
    "math": (24, 1536, 497),
    "bfcl": (16, 384, 1000),
    "irrelevance": (10, 384, 10),
    "first": (8, 384, 160),
    "memory": (4, 96, 40),
}
TIMING = ((1, 512), (8, 4096), (1, 16384))


def plan(section):
    return dict(
        method=section,
        arms=list(MODELS),
        source=BUNDLE,
        assets=FILES,
        loop60=PROFILE,
        metrics=SCOPES[section],
        requests={k: list(v) for k, v in BUDGET.items()},
        greedy=True,
        thinking=False,
    )


def validate(cfg):
    rest = {k: v for k, v in cfg.items() if k != "trial"}
    package_transfer.validate(rest)
    section = cfg["trial"]["method"]
    if (
        section not in SCOPES
        or stamp(cfg["trial"]) != stamp(plan(section))
        or cfg["deployment"] != PACKAGE
        or cfg["selection"] != dict(candidate=57, cache="batched", sha256=batch_delivery.PIN)
    ):
        raise ValueError("Unexpected evaluation matrix")
    return rest


def pinned(series):
    folder = series / BUNDLE
    for f, key in FILES.items():
        p = folder / f
        if p.resolve() != p or sha256(p) != key:
            raise ValueError(f"Data lock changed {f}")
    assets = read(folder / "assets.json")
    for tag in FORMS.values():
        mlx_text.check(folder / tag, tag, assets[tag], verify=False)
    q = read(folder / "matrix-inputs.json")
    keys = read(folder / "matrix-rubric.json")
    if q.keys() != keys.keys() or any(
        row["id"] != i or "target" in row or "solution" in row for i, row in q.items()
    ):
        raise ValueError("Mismatched questions and verifiers")
    if Counter(r["kind"] for r in q.values()) != {k: v[2] for k, v in BUDGET.items()}:
        raise ValueError("Incorrect input size")
    p = series / "annekov_sid_noise_test_60/runs/probe-config.json"
    if p.resolve() != p or sha256(p) != PROFILE:
        raise ValueError("Changed #60")
    frozen = read(p)
    runtime_trial.validate(frozen)
    return folder, assets, q, keys, frozen


def engine_for(label, tk, rest, package, extra, *, audit=True):
    folder, assets, frozen, parent = extra
    if label == "Loop-60":
        engine = runtime_trial.engine(frozen, "Packed", ROOT, parent)
        receipt = runtime_trial.apply(engine.model, frozen, "Packed")
        if receipt["after"] != 4070603040:
            raise ValueError("Changed #60 packing")
        proof = dict(source=PROFILE, experiment=60)
    elif label == "Loop-57":
        engine, digest = batch_delivery.load_engine("Packed", package, rest, tk)
        batch_delivery.check_modules(engine, "Packed")
        if digest != WEIGHTS:
            raise ValueError("Changed #57 tensors")
        proof = dict(source=digest, experiment=57)
    else:
        engine, _ = batch_delivery.load_engine("OCC", package, rest, tk)
        batch_delivery.check_modules(engine, "OCC")
        if label == "OCC":
            proof = dict(source=rest["teacher_revision"])
        else:
            tag = FORMS[label]
            proof = mlx_text.apply(engine.model, folder / tag, tag, assets[tag], verify=audit)
    proof["weights"] = memory(engine.model)
    if (
        label not in FORMS
        and proof["weights"]
        != {"OCC": 8411502848, "Loop-57": 5118523680, "Loop-60": 4070603040}[label]
    ):
        raise ValueError("Unexpected CUDA size")
    return engine, proof


def prepare(cases, tk, kinds):
    packs = {}
    for kind in kinds:
        rows = []
        for name, case in cases.items():
            if case["kind"] == kind:
                ids = render(case, tk)
                if not ids or len(ids) + BUDGET[kind][1] > 65536:
                    raise ValueError("Invalid prompt size")
                rows.append((name, ids, stamp(ids)))
        if len(rows) != BUDGET[kind][2]:
            raise ValueError("Incomplete suite")
        packs[kind] = sorted(rows, key=lambda v: (len(v[1]), v[0]))
    return packs


def generate(engine, label, kind, rows, tk, cases, keys):
    batch, limit, total = BUDGET[kind]
    records = []
    path = ROOT / f"runs/probe-responses-{label}-{kind}.jsonl"
    with path.open("x", encoding="utf8") as f:
        for offset in range(0, len(rows), batch):
            group = rows[offset : offset + batch]
            start = time.perf_counter()
            outputs = engine.generate(
                [r[1] for r in group], limit, tk.pad_token_id, {tk.eos_token_id}
            )
            elapsed = max(time.perf_counter() - start, 1e-9)
            for (i, prompt, identity), ids in zip(group, outputs, strict=True):
                if not ids or len(ids) > limit or tk.eos_token_id in ids[:-1]:
                    raise ValueError("Generation boundary")
                complete = ids[-1] == tk.eos_token_id
                if len(ids) < limit and not complete:
                    raise ValueError("Premature termination")
                text = tk.decode(ids[:-1] if complete else ids, skip_special_tokens=False)
                info = evaluate(cases[i], keys[i], text, complete)
                row = dict(
                    id=i,
                    prompt_sha256=identity,
                    input_length=len(prompt),
                    complete=complete,
                    generated=len(ids),
                    cluster=info.get("scenario", identity),
                    **info,
                )
                records.append(row)
                f.write(
                    json.dumps(dict(**row, tokens=ids, response=text), ensure_ascii=False) + "\n"
                )
            f.flush()
            tracking.log(
                dict(
                    kind=f"matrix/{label}/{kind}",
                    step=len(records),
                    n=len(records),
                    batch_seconds=elapsed,
                    output_tokens_per_second=sum(map(len, outputs)) / elapsed,
                )
            )
            if offset % (batch * 4) == 0 or len(records) == total:
                print(label, kind, len(records), "/", total, flush=True)
    if len(records) != total:
        raise ValueError("Missing generations")
    return records


def summarize(items):
    return dict(
        score=sum(v["score"] for v in items) / len(items),
        count=len(items),
        complete=sum(v.get("complete", True) for v in items),
        valid=sum(v.get("valid", True) for v in items),
        generated=sum(v.get("generated", 0) for v in items),
    )


def finalize(section, results, metrics, info):
    tasks = {}
    for key in SCOPES[section]:
        group = metrics[key]
        base = group["OCC"]
        tasks[key] = {label: pair(base, group[label]) for label in MODELS}
    return checked(
        dict(
            section=section,
            release=stamp(dict(bundle=BUNDLE, files=FILES, baseline=PACKAGE, challenger=PROFILE)),
            job=ROOT.name,
            gpu=torch.cuda.get_device_name(),
            models=results,
            tasks=tasks,
            protocol=info,
        )
    )


def run(cfg):
    from transformers import AutoTokenizer

    from occ_distill.evaluation import matrix_search
    from occ_distill.evaluation.tiny import run_tiny
    from occ_distill.evaluation.ruler import run_ruler
    from occ_distill.evaluation.common import OUTPUT, progress
    from occ_distill.evaluation.latency import measure
    from occ_distill.runtime.provenance import record_evaluation
    from occ_distill.training.loop_recovery import source_identity, verify_evaluation_files
    from occ_distill.evaluation.transfer_suite import protected_inputs

    rest = validate(cfg)
    folder, assets, cases, keys, frozen = pinned(ROOT.parent)
    section = cfg["trial"]["method"]
    torch.manual_seed(rest["seed"])
    torch.set_num_threads(8)
    model = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model, rest)
    verify_evaluation_files(rest)
    guard = protected_inputs(rest, model)
    package = package_transfer.pending(rest, ROOT.parent)
    parent = runtime_trial.paths(frozen, ROOT.parent)["Packed"]
    extra = (folder, assets, frozen, parent)
    tk = AutoTokenizer.from_pretrained(model, local_files_only=True)
    record_evaluation(None, ["OCC"])
    provenance = read(OUTPUT / "provenance.json")
    provenance["identity"].update(trial=cfg["trial"], guards=rest["inputs"], contrasts=list(MODELS))
    atomic_json(OUTPUT / "provenance.json", provenance)
    results = {}
    metrics = {k: {} for k in SCOPES[section]}
    kinds = {
        "core": [],
        "reason": ["gsm8k", "math"],
        "agents": ["bfcl", "irrelevance", "first", "memory"],
    }[section]
    packs = prepare(cases, tk, kinds)
    if section == "agents":
        index = matrix_search.build(folder, assets)
        print("Indexed search documents", len(index.rows), flush=True)
    if section == "core":
        with (ROOT / "data/test.jsonl").open() as f:
            pool = [x for line in f for x in json.loads(line)["ids"]]
    step = 0
    for label in MODELS:
        gc.collect()
        torch.cuda.empty_cache()
        torch.manual_seed(rest["seed"])
        progress(f"Preparing {section} {label}", model=label)
        engine, proof = engine_for(label, tk, rest, package, extra)
        arm = results[label] = dict(**proof, scores={}, details={}, timing=[])

        def add(key, records, arm=arm, label=label):
            if len(records) != N[key]:
                raise ValueError("Wrong benchmark size")
            stats = summarize(records)
            arm["scores"][key] = stats["score"]
            arm["details"][key] = stats
            metrics[key][label] = scored(records)
            tracking.log(dict(kind=f"bench/{label}/{key}", step=step + 1, **stats))
            return stats["score"]

        def milestone(phase, arm=arm, label=label, **values):
            nonlocal step
            step += 1
            atomic_json(ROOT / "runs/probe-partial.json", dict(models=results, step=step))
            emit(
                "probe_progress",
                step=step,
                model=label,
                phase=phase,
                weights_gib=arm["weights"] / 2**30,
                **values,
            )

        try:
            if section == "core":
                for suite, runner in [("tiny", run_tiny), ("ruler", run_ruler)]:
                    engine.release_batch()
                    torch.manual_seed(rest["seed"])
                    runner(engine, tk, label)
                    if not suite_complete(OUTPUT, label, suite):
                        raise ValueError("Incomplete suite")
                    values = {
                        key: add(key, read(OUTPUT / label / (key + ".json"))["records"])
                        for key in SUITE_RESULTS[suite]
                    }
                    milestone(suite, **values)
                verify_benchmark(OUTPUT / label, guard)
                for batch, length in TIMING:
                    prompts = [pool[i * 1000 : i * 1000 + length] for i in range(batch)]
                    row = measure(engine, prompts, tk, 256, 3)
                    if not row["finite_final_logits"]:
                        raise ValueError("Nonfinite logits")
                    atomic_json(ROOT / f"runs/probe-time-{label}-{batch}-{length}.json", row)
                    record = dict(
                        batch=batch,
                        length=length,
                        peak_gib=row["scenario_peak_allocated_bytes"] / 2**30,
                        tps=row["decode_tokens_per_second"],
                        ttft_ms=row["ttft_p50_ms"],
                    )
                    arm["timing"].append(record)
                    milestone("latency", **record)
            else:
                overlap = []
                for kind in kinds:
                    progress(f"Generating {label} {kind}", model=label)
                    engine.release_batch()
                    data = generate(engine, label, kind, packs[kind], tk, cases, keys)
                    atomic_json(ROOT / f"runs/probe-scores-{label}-{kind}.json", data)
                    if kind == "gsm8k":
                        values = dict(
                            GSM8K=add("GSM8K", data),
                            new=add("GSM8K-new", [x for x in data if not x["seen"]]),
                            last_number=sum(r["last_number"] for r in data) / len(data),
                        )
                    elif kind == "math":
                        values = dict(math=add("MATH-clean", data))
                    elif kind == "bfcl":
                        overlap = [x for x in data if keys[x["id"]]["subset"]]
                        values = dict(BFCL=add("BFCL-Python", data))
                    elif kind == "irrelevance":
                        values = dict(BFCL40=add("BFCL-40", overlap + data))
                    elif kind == "first":
                        values = dict(first_action=add("BFCL-First", data))
                    else:
                        values = dict(history=add("BFCL-History", data))
                    milestone(
                        kind,
                        complete_fraction=sum(r["complete"] for r in data) / len(data),
                        valid_fraction=sum(r["valid"] for r in data) / len(data),
                        **values,
                    )
                if section == "agents":
                    engine.release_batch()
                    d = matrix_search.run(engine, tk, label)
                    rows = [
                        dict(id=r["id"], score=r["score"], generated=r["assistant_tokens"])
                        for r in d["records"]
                    ]
                    atomic_json(ROOT / f"runs/probe-scores-{label}-search.json", rows)
                    milestone("search", search=add("BrowseComp-Plus", rows))
        finally:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
    verify_evaluation_files(rest)
    if step != len(MODELS) * (2 if section == "reason" else 5):
        raise ValueError("Incorrect budget")
    table = finalize(section, results, metrics, cfg["trial"])
    atomic_json(ROOT / "runs/probe-table.json", table)
    atomic_json(
        ROOT / "runs/probe-results.json", dict(models=results, section=section, gpu=table["gpu"])
    )
    # Each job publishes its own complete frame. The last writer merges all completed sections.
    import fcntl

    dest = folder / "comparison"
    dest.mkdir(exist_ok=True)
    if dest.resolve() != dest:
        raise ValueError("Invalid output directory")
    with (dest / ".matrix.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        atomic_json(dest / (section + ".json"), table)
        write_report(
            dest,
            [
                read(dest / (part + ".json"))
                for part in SCOPES
                if (dest / (part + ".json")).is_file()
            ],
        )
    progress("Completed paired comparison", complete=True)
    emit(
        "probe_complete",
        step=step,
        models=len(MODELS),
        examples=sum(N[k] for k in SCOPES[section] if k not in ["GSM8K-new", "BFCL-40"])
        * len(MODELS)
        + (70 if section == "agents" else 0),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    cfg = read(parser.parse_args().profile)
    validate(cfg)
    tracking.start("loop-" + cfg["trial"]["method"])
    try:
        run(cfg)
    finally:
        tracking.finish()


if __name__ == "__main__":
    main()
