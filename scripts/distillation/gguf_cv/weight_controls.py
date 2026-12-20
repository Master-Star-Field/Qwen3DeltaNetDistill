"""Quantization controls calculated from the replay alone, without any evaluation prompts."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from layout import GGUF, LIMIT, Q4, Q6, TYPE, byte_count, check, plan
from tracking import PROTOCOL, verify, write


def knapsack(items, capacity):
    """Exact 0/1 optimization. On exact ties prefer smaller size and stable names."""
    if capacity < 0 or any(
        not isinstance(size, int) or size <= 0 or not math.isfinite(gain)
        for size, gain in items.values()
    ):
        raise ValueError("invalid cost or gain")
    options = {0: (0.0, ())}
    for key, (cost, gain) in sorted(items.items()):
        for old, (value, selected) in sorted(options.items(), reverse=True):
            new = old + cost
            if new <= capacity and (new not in options or value + gain > options[new][0]):
                options[new] = (value + gain, (*selected, key))
    size = max(options, key=lambda c: (options[c][0], -c))
    return size, *options[size]


def study(folder):
    task = folder / "annenkov_cv_4"
    verify(task)
    ref = json.loads((task / "results.json").read_bytes())
    pins = json.loads((task / "receipt.json").read_bytes())["params"]
    check(
        pins["revision"] == PROTOCOL["revision"] and len(ref["tensors"]) == 441, "replay metadata"
    )
    s = GGUF(folder / "OCC-4B-Q4_K_M.gguf")
    core = [x for x in ref["tensors"] if x["layer"] != 32]
    check(
        len(core) == 426
        and all(x["exact"] and x["kind"] == TYPE[s.tensors[x["name"]].kind] for x in core),
        "replay mismatch",
    )
    alternatives = [x for x in core if "alternate" in x]
    check(
        len(alternatives) == 101 and not any(x["kind"] == x["alternate"] for x in alternatives),
        "intervention coverage",
    )
    originals, size = plan(s, "text")
    signal = math.fsum(r["signal"] for r in core if "signal" in r)

    def score(assignment):
        cost = sum(
            byte_count(s.tensors[n].dims, t)
            for n, t in assignment.items()
            if s.tensors[n].layer != 32
        )
        loss = 0.0
        per_family = Counter()
        for x in core:
            n = x["name"]
            q = TYPE[assignment[n]]
            if q == x["kind"]:
                loss += x.get("squared_error", 0.0)
            else:
                check(q == x["alternate"], "missing replacement")
                loss += x["alternate_squared_error"]
            if assignment[n] == Q6:
                per_family[x["family"]] += 1
        return dict(
            text_bytes=cost,
            weight_sse=loss,
            relative_norm=math.sqrt(loss / signal),
            q6=dict(per_family),
        )

    results = {}
    for tag in PROTOCOL["variants"]:
        if tag == "teacher":
            continue
        mapping, payload = plan(s, tag)
        results[tag] = dict(payload=payload, **score(mapping))
    check(results["release"]["text_bytes"] == results["text"]["payload"] == size, "text budget")
    optimizers = {}
    for relax in (False, True):
        low = originals.copy()
        options = {}
        for x in alternatives:
            n = x["name"]
            if not relax and originals[n] == Q6:
                continue
            dims = s.tensors[n].dims
            diff = x["squared_error"] - x["alternate_squared_error"]
            gain = diff if originals[n] == Q4 else -diff
            low[n] = Q4
            options[n] = (byte_count(dims, Q6) - byte_count(dims, Q4), gain)
        before = score(low)
        for limit in [LIMIT, size] if relax else [LIMIT]:
            cost, value, chosen = knapsack(options, limit - before["text_bytes"])
            after = low.copy()
            after.update({n: Q6 for n in chosen})
            rec = score(after)
            check(rec["text_bytes"] == before["text_bytes"] + cost <= limit, "counted cost")
            check(
                math.isclose(rec["weight_sse"], before["weight_sse"] - value, rel_tol=1e-10), "gain"
            )
            tag = ("remap" if relax else "upgrade") + ("_cap" if limit == LIMIT else "_text")
            optimizers[tag] = dict(
                eligible=len(options),
                limit=limit,
                replacements={n: TYPE[v] for n, v in after.items() if originals[n] != v},
                **rec,
            )
    families = {}
    for fam in sorted({x["family"] for x in alternatives}):
        rows = [x for x in alternatives if x["family"] == fam]
        group = dict(tensors=len(rows), params=sum(x["params"] for x in rows))
        base = sum(x["signal"] for x in rows)
        for kind in ("Q4_K", "Q6_K"):
            err = sum(
                x["squared_error"] if x["kind"] == kind else x["alternate_squared_error"]
                for x in rows
            )
            group[kind] = dict(relative_norm=math.sqrt(err / base), weight_sse=err)
        group["extra_bytes"] = group["params"] * 66 // 256
        families[fam] = group
    return dict(
        control="fixed quantized matrices only; squared error measured on the same weights",
        evidence=json.loads((task / "COMPLETE").read_bytes())["manifest"],
        eligible_tensors=len(alternatives),
        quantized_signal=signal,
        plans=results,
        matched_precision=families,
        weight_only_candidates=optimizers,
        observation="No output metric has been used or measured for these candidates.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = study(args.folder)
    print(write(args.output, result))
    for k, obj in result["weight_only_candidates"].items():
        print(k, obj["text_bytes"], round(obj["weight_sse"], 3), obj["q6"])
