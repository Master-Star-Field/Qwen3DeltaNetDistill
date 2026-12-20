"""Run one predeclared, CPU-only, teacher-forced intervention."""

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from statistics import mean

import numpy as np
from native import Engine
from panel import SEED, prepare
from tracking import HERE, monitor, now, seal, sha, start, verify, write
from tracking import PROTOCOL as P


def positions(n):
    if n < 4:
        raise ValueError("prompt too short")
    return [n * i // 4 - 1 for i in range(1, 5)]


def logp(x):
    y = x.astype(np.float64)
    y -= y.max(axis=-1, keepdims=True)
    return y - np.log(np.exp(y).sum(axis=-1, keepdims=True))


def metrics(x, record):
    choices = x[-1, record["choice_tokens"]]
    return dict(
        pred=int(choices.argmax()),
        gold=record["gold"],
        nll=float(-logp(choices)[record["gold"]]),
        scores=choices.tolist(),
        top=x.argmax(-1).tolist(),
    )


def distance(t, x):
    if t.shape != x.shape or t.ndim != 2:
        raise ValueError("unmatched logits")
    pt = logp(t)
    kl = (np.exp(pt) * (pt - logp(x))).sum(-1)
    if not np.all(np.isfinite(kl)) or kl.min() < -1e-10:
        raise ValueError("invalid KL")
    return dict(
        kl=float(kl.mean()),
        kl_rows=kl.tolist(),
        top_agree=float(np.mean(t.argmax(-1) == x.argmax(-1))),
    )


def summarize(rows):
    out = {
        "accuracy": 100 * mean(r["gold"] == r["pred"] for r in rows),
        "choice_nll": mean(r["nll"] for r in rows),
    }
    if "kl" in rows[0]:
        out.update(
            kl=mean(r["kl"] for r in rows),
            top1_agreement=100 * mean(r["top_agree"] for r in rows),
            decision_agreement=100 * mean(r["pred"] == r["teacher"] for r in rows),
        )
    if "exact" in rows[0]:
        out.update(
            identical_pct=100 * mean(r["exact"] for r in rows),
            max_abs_diff=max(r["max_abs_diff"] for r in rows),
        )
    return out


def evaluate(engine, exp, a, root, panels, ref):
    split_stats = {}
    total = 0
    reference = a.variant in ("release", "teacher")
    for split, records in panels.items():
        rows = []
        with (root / f"{split}.jsonl").open("x", encoding="utf-8") as fp:
            for i, r in enumerate(records, 1):
                ticks = time.perf_counter()
                x = engine.logits(r["tokens"], positions(len(r["tokens"])))
                total += 1
                row = dict(
                    uid=r["uid"],
                    task=r["task"],
                    step=total,
                    split=split,
                    tokens=len(r["tokens"]),
                    seconds=time.perf_counter() - ticks,
                    **metrics(x, r),
                )
                if reference:
                    np.save(root / f"{split}-{i}.npy", x, allow_pickle=False)
                if ref:
                    t = np.load(ref / f"{split}-{i}.npy", allow_pickle=False)
                    if a.variant == "text":
                        row.update(
                            exact=bool(np.array_equal(x, t)),
                            max_abs_diff=float(np.abs(x - t).max()),
                        )
                    elif a.variant == "teacher":
                        row["reference_kl"] = distance(x, t)["kl"]
                    else:
                        row.update(teacher=metrics(t, r)["pred"], **distance(t, x))
                fp.write(json.dumps(row, allow_nan=False) + "\n")
                fp.flush()
                rows.append(row)
                if i % 24 == 0 or i == len(records):
                    stats = summarize(rows)
                    if a.variant == "teacher":
                        stats["release_kl"] = mean(r["reference_kl"] for r in rows)
                    exp.log_metrics({split + "/" + k: v for k, v in stats.items()}, step=total)
                    exp.log_metric("evaluated_questions", total, step=total)
                    print(now(), split, i, total, stats, flush=True)
                    monitor("progress", a.name, total)
        split_stats[split] = dict(
            overall=stats,
            by_task={
                k: summarize([r for r in rows if r["task"] == k])
                for k in sorted({r["task"] for r in rows})
            },
        )
    return split_stats


def run(a):
    if a.variant not in P["variants"] or P["seed"] != SEED:
        raise ValueError("unregistered protocol")
    data = a.data.resolve(strict=True)
    root = data / a.name
    if root.exists() or root.is_symlink() or root.parent != data:
        raise ValueError("result directory conflict")
    if a.variant in ("release", "teacher"):
        label = "Q4_K_M" if a.variant == "release" else "BF16"
        weights = data / f"OCC-4B-{label}.gguf"
        expected = P["sha256"][label]
    else:
        weights = data / (a.variant + ".gguf")
        expected = json.loads(weights.with_suffix(".json").read_bytes())["sha256"]
    if sha(weights) != expected:
        raise ValueError("unexpected model digest")
    panels = json.loads((data / "panel.json").read_bytes())
    if a.scope in ("screen", "holdout"):
        panels = {a.scope: panels[a.scope]}
    else:
        panels = {k: panels[k] for k in ("screen", "holdout")}
    ref = None
    if a.variant != "release":
        ref = data / ("annenkov_cv_1" if a.variant in ("teacher", "text") else "annenkov_cv_2")
        verify(ref)
        prior = json.loads((ref / "receipt.json").read_bytes())["params"]
        if prior["panel_sha256"] != sha(data / "panel.json") or prior["protocol"] != sha(
            HERE / "protocol.json"
        ):
            raise ValueError("unmatched protocol")
        if prior["native_sha256"] != sha(data / "llama/occ_cpu.dll"):
            raise ValueError("native bridge changed")
        for split, rows in panels.items():
            saved = (ref / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
            keys = [(r["uid"], r["gold"], len(r["tokens"])) for r in rows]
            actual = [(r["uid"], r["gold"], r["tokens"]) for r in map(json.loads, saved)]
            if keys != actual:
                raise ValueError("reference records changed")
    engine = Engine(data / "llama")
    engine.load(weights, P["threads"], P["context"])
    if a.variant == "release":
        full = prepare(engine, a.tiny, a.archive, P["n_screen"], P["n_holdout"], P["max_prompt"])
        if full != panels:
            raise ValueError("panel drift")
    root.mkdir()
    for path in [*HERE.glob("*.py"), HERE / "cpu.cpp", HERE / "protocol.json"]:
        shutil.copyfile(path, root / path.name)
    params = dict(
        variant=a.variant,
        recipe=P["variants"][a.variant],
        scope=a.scope,
        model_sha256=expected,
        file_bytes=weights.stat().st_size,
        training_steps=0,
        device="cpu",
        threads=P["threads"],
        context=P["context"],
        engine=P["cpu_engine"],
        n_layers=engine.layers[0],
        mtp_layers=engine.layers[1],
        use_mtp=False,
        panel_sha256=sha(data / "panel.json"),
        protocol=sha(HERE / "protocol.json"),
        native_sha256=sha(data / "llama/occ_cpu.dll"),
        questions=sum(map(len, panels.values())),
        positions_per_prompt=4,
    )
    exp = start(root, a.name, params)
    try:
        stats = evaluate(engine, exp, a, root, panels, ref)
        write(root / "results.json", stats)
        exp.log_metric("file_bytes", params["file_bytes"], step=params["questions"])
        exp.log_metric("probe_complete", 1, step=params["questions"])
    except Exception:
        monitor("status", a.name, "failed")
        raise
    finally:
        engine.close()
        exp.end()
    seal(root)
    monitor("status", a.name, "completed")
    print("verified", a.name, flush=True)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser()
    for key in ["data", "tiny", "archive"]:
        parser.add_argument("--" + key, type=Path, required=key == "data")
    parser.add_argument("name")
    parser.add_argument("variant")
    parser.add_argument("scope", choices=["screen", "holdout", "both"])
    run(parser.parse_args())
