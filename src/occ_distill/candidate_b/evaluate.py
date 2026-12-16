"""Locked evaluation, invoked only after the final model and policy are sealed."""

import gc
import time
import statistics

import torch

from occ_distill.data.unseen_pairs import SUITES, prepare
from occ_distill.evaluation.matrix_metrics import stamp, render, evaluate

from .train import progress
from .metrics import (
    TINY_TASKS,
    TOKEN_LIMITS,
    N,
    checked,
    compare,
    decision,
    select_matrix,
    strict_answer,
)
from .routing import FULL
from .protocol import read, fingerprint
from .artifacts import atomic
from .inference import Requests, choice_scores


def tiny(engine, tk, name, docs):
    if name != "tinyGSM8k":
        scores = choice_scores(engine, docs, tk)
        return [
            dict(id=d["id"], prompt_sha256=d["prompt_sha256"], score=decision(d, v), log_sums=v)
            for d, v in zip(docs, scores, strict=True)
        ]
    seqs = [(tk(d["arguments"][0][0], add_special_tokens=False).input_ids, d) for d in docs]
    seqs.sort(key=lambda r: len(r[0]))
    records = []
    for i in range(0, len(seqs), 8):
        b = seqs[i : i + 8]
        out = engine.generate([x[0] for x in b], 256, tk.pad_token_id, {tk.eos_token_id})
        for (_, doc), ids in zip(b, out, strict=True):
            text = tk.decode(ids, skip_special_tokens=True)
            answer = strict_answer(text)
            records.append(
                dict(
                    id=doc["id"],
                    prompt_sha256=doc["prompt_sha256"],
                    score=float(answer == doc["answer"]),
                    response=text,
                    tokens=ids,
                    parsed=answer,
                )
            )
    return records


def matrix_batches(cases, kind, tk):
    batch, limit, count = TOKEN_LIMITS[kind]
    rows = [(uid, render(row, tk)) for uid, row in cases.items() if row["kind"] == kind]
    if len(rows) != count or any(not x or len(x) + limit > 65536 for _, x in rows):
        raise ValueError("incomplete matrix")
    rows.sort(key=lambda v: (len(v[1]), v[0]))
    for j in range(0, count, batch):
        yield rows[j : j + batch], limit


def matrix(engine, tk, folder, cases, keys, kind):
    """Never execute generated calls. Resume complete batches only."""
    records = []
    for j, (items, limit) in enumerate(matrix_batches(cases, kind, tk)):
        path = folder / kind / f"{j:04d}.json"
        prompts = [x for _, x in items]
        hashes = [stamp(p) for p in prompts]
        if not path.exists():
            ids = engine.generate(prompts, limit, tk.pad_token_id, {tk.eos_token_id})
            rows = []
            for (uid, _), tokens, sig in zip(items, ids, hashes, strict=True):
                if not tokens or len(tokens) > limit or tk.eos_token_id in tokens[:-1]:
                    raise ValueError("invalid generation boundary")
                complete = tokens[-1] == tk.eos_token_id
                if len(tokens) < limit and not complete:
                    raise ValueError("truncated decode")
                text = tk.decode(tokens[:-1] if complete else tokens, skip_special_tokens=False)
                data = evaluate(cases[uid], keys[uid], text, complete)
                rows.append(
                    dict(
                        id=uid,
                        prompt_sha256=sig,
                        complete=complete,
                        response=text,
                        tokens=tokens,
                        cluster=data.get("scenario", sig),
                        **data,
                    )
                )
            atomic(path, dict(records=rows, checksum=fingerprint(rows)))
        saved = read(path)
        rows = saved["records"]
        if (
            saved["checksum"] != fingerprint(rows)
            or [r["id"] for r in rows] != [u for u, _ in items]
            or hashes != [r["prompt_sha256"] for r in rows]
        ):
            raise ValueError("matrix batch changed on resume")
        records.extend(
            [{k: v for k, v in r.items() if k not in ("response", "tokens")} for r in rows]
        )
    return records


def transfer(engine, tk, folder):
    from occ_distill.evaluation.unseen_probe import suite_scores

    rows, info = prepare(
        read(folder / "transfer.json"), "C", lambda x: tk(x, add_special_tokens=False).input_ids
    )
    return {
        s: suite_scores(
            engine, [r for r in rows if r["dataset"] == s], info["labels"], tk.pad_token_id, 16
        )
        for s in SUITES
    }


def emit(bench, rows, root, label, exp, c):
    data = checked(bench, rows)
    v = 100 * sum(s for s, _ in data.values()) / len(data)
    exp.log_metrics({f"bench/{label}/{bench}": v}, step=c["steps"])
    atomic(
        root / "runs/summary" / label / (bench + ".json"),
        dict(benchmark=bench, model=label, step=c["steps"], count=len(rows), score_pct=v),
    )
    print(label, bench, len(data), v, flush=True)


def panel(root, c, artifacts, engine, tk, inputs, label, search, exp):
    from occ_distill.evaluation import matrix_search
    from occ_distill.evaluation.ruler import run_ruler
    from occ_distill.evaluation.common import OUTPUT

    if OUTPUT != root / "runs/evaluation":
        raise RuntimeError("unsafe evaluation root")
    result = {}
    dest = OUTPUT / label
    dest.mkdir(exist_ok=True, parents=True)
    marker = dest / "binding.json"
    proof = dict(identity=fingerprint(artifacts), label=label)
    if marker.exists() and read(marker) != proof:
        raise ValueError("wrong panel identity")
    atomic(marker, proof)

    def include(name, records):
        emit(name, records, root, label, exp, c)
        result[name] = records
        progress(root, label, len(result), len(N))

    for name in TINY_TASKS:
        path = dest / (name + ".json")
        if not path.exists():
            records = tiny(engine, tk, name, read(inputs / "tiny" / (name + ".json")))
            atomic(path, dict(records=records))
        include(name, read(path)["records"])
    engine.release_batch()
    run_ruler(engine, tk, label)
    include("RULER", read(dest / "RULER.json")["records"])
    cases = read(inputs / "matrix-inputs.json")
    keys = read(inputs / "matrix-rubric.json")
    kinds = {kind: matrix(engine, tk, dest / "batches", cases, keys, kind) for kind in TOKEN_LIMITS}
    for bench, rows in select_matrix(kinds, keys).items():
        include(bench, rows)
        atomic(dest / (bench + ".json"), dict(records=rows))
    engine.release_batch()
    if not (dest / "transfer.json").exists():
        atomic(dest / "transfer.json", transfer(engine, tk, inputs))
    engine.release_batch()
    if not (dest / "BrowseComp-Plus.json").exists() and not search:
        corpus = root.parent / "occ-matrix-20261213-r1"
        # build() writes only this process's temporary question file. A prior
        # attempt may have left it behind. Do not reuse unverified temp files.
        tmp = root / "tmp/browse/data/evaluation/browsecomp.json"
        if tmp.exists():
            if tmp.is_symlink() or read(tmp) != matrix_search.questions(
                corpus / "search-cases-encoded.json"
            ):
                raise ValueError("unexpected temporary search input")
            tmp.unlink()
        search.append(matrix_search.build(corpus, read(inputs / "assets.json")))
    d = matrix_search.run(engine, tk, label)
    include("BrowseComp-Plus", d["records"])
    if set(result) != set(N):
        raise ValueError("missing evaluation scores")
    baseline = read(inputs / "baseline.json")
    comparison = compare(result, baseline, read(inputs / "external.json")["scores"])
    comparison["requests_this_invocation"] = engine.usage()
    atomic(dest / "comparison.json", comparison)
    return result


@torch.inference_mode()
def fixed_work(engine, prompts, pad):
    """End-to-end warm greedy timing, including feature extraction and regrouping."""
    durations = []
    engine.release_batch()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for i in range(4):
        torch.cuda.synchronize()
        t = time.perf_counter()
        output = engine.generate(prompts, 256, pad, set())
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t
        if not all(len(x) == 256 for x in output):
            raise RuntimeError("fixed-work decode did not finish")
        if i:
            durations.append(elapsed)
    return dict(
        batch=len(prompts),
        length=len(prompts[0]),
        new_tokens=256,
        seconds=durations,
        tokens_per_second=256 * len(prompts) / statistics.median(durations),
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )


def timings(root, engine, tk, label, c, exp):
    # Previous timing shapes, from one non-benchmark, non-training text pool.
    from occ_distill.evaluation.latency import measure

    dst = root / "runs/timing" / (label + ".json")
    if dst.exists():
        return
    with (root / "data/test.jsonl").open() as f:
        import json

        pool = []
        for line in f:
            pool.extend(json.loads(line)["ids"])
            if len(pool) >= 16384:
                break
    if len(pool) < 16384:
        raise ValueError("not enough warm timing tokens")
    rows = []
    for b, n in ((1, 512), (8, 4096), (1, 16384)):
        prompts = [pool[i * 1000 : i * 1000 + n] for i in range(b)]
        row = fixed_work(engine, prompts, tk.pad_token_id)
        row["prompt_digest"] = fingerprint(prompts)
        if label != "B-auto":
            fixed = engine.bind(()) if label == "B-full" else engine
            d = measure(fixed, prompts, tk, 256, 3)
            if not d["finite_final_logits"]:
                raise FloatingPointError("invalid timed logits")
            row["decode"] = d
        rows.append(row)
        exp.log_metrics(
            {
                f"speed/{label}/{b}x{n}/end_to_end": row["tokens_per_second"],
                f"speed/{label}/{b}x{n}/peak_GiB": row["peak_allocated"] / 2**30,
            },
            step=c["steps"],
        )
    atomic(dst, dict(materialized_dtype="bf16", loading_excluded=True, measurements=rows))


def run_evaluation(root, c, artifacts, student, rotary, router, tk, inputs, exp):
    from occ_distill.evaluation.matrix_table import pair

    search = []
    data = {}
    for label, policy in (("B-full", FULL), ("B-auto", artifacts["policy"])):
        engine = Requests(student, rotary, router, policy)
        try:
            timings(root, engine, tk, label, c, exp)
            data[label] = panel(root, c, artifacts, engine, tk, inputs, label, search, exp)
        finally:
            engine.release_batch()
    delta = {k: pair(checked(k, data["B-full"][k]), checked(k, data["B-auto"][k])) for k in N}
    atomic(root / "runs/evaluation/routing_vs_full.json", delta)
