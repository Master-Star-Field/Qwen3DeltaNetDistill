"""Portable archived scoring and paired intervals, without any workflow side effects."""

import re
import math

from occ_distill.evaluation.protocol import TINY_TASKS
from occ_distill.evaluation.matrix_table import N, pair, scored

PRIMARY = (*TINY_TASKS, "RULER", "BFCL-Python", "BFCL-40", "BFCL-First", "BFCL-History")
TOKEN_LIMITS = {
    "gsm8k": (24, 1024, 1319),
    "math": (24, 1536, 497),
    "bfcl": (16, 384, 1000),
    "irrelevance": (10, 384, 10),
    "first": (8, 384, 160),
    "memory": (4, 96, 40),
}


def strict_answer(text):
    for stop in ("Question:", "</s>", "<|im_end|>"):
        text = text.split(stop, 1)[0]
    match = re.search(r"#### (\-?[0-9\.,]+)", text)
    if not match:
        return None
    return match[1].replace(",", "").removesuffix(".")


def decision(doc, log_sums):
    if not log_sums or not all(math.isfinite(v) for v in log_sums):
        raise ValueError("non-finite or absent scores")
    if "positive" in doc:
        exps = [math.exp(x - max(log_sums)) for x in log_sums]
        return sum(exps[i] for i in doc["positive"]) / sum(exps)
    best = max(range(len(log_sums)), key=lambda j: log_sums[j] / doc["lengths"][j])
    return float(best == doc["target"])


def select_matrix(kinds, keys):
    return {
        "GSM8K": kinds["gsm8k"],
        "GSM8K-new": [r for r in kinds["gsm8k"] if not r["seen"]],
        "MATH-clean": kinds["math"],
        "BFCL-Python": kinds["bfcl"],
        "BFCL-40": [x for x in kinds["bfcl"] if keys[x["id"]]["subset"]] + kinds["irrelevance"],
        "BFCL-First": kinds["first"],
        "BFCL-History": kinds["memory"],
    }


def checked(bench, records):
    if len(records) != N[bench]:
        raise ValueError(f"wrong sample count for {bench}")
    return scored(records)


def prompts(records, required=True):
    result = {str(r["id"]): r.get("prompt_sha256") for r in records}
    if required and any(not re.fullmatch("[0-9a-f]{64}", x or "") for x in result.values()):
        raise ValueError("missing input digest for paired scores")
    return result


def compare(panel, baseline, reference, strict=None):
    """Rounded external results are diagnostic only, never a paired success."""
    if set(panel) != set(N) or set(baseline) != set(N) or set(reference) != set(PRIMARY):
        raise ValueError("incomplete comparison matrix")
    stats = {}
    for name in N:
        chosen = checked(name, panel[name])
        base = checked(name, baseline[name])
        # Search is an interactive transcript. Its 40 questions are pinned as a file.
        required = name != "BrowseComp-Plus"
        if prompts(panel[name], required) != prompts(baseline[name], required):
            raise ValueError("paired prompts differ")
        row = pair(base, chosen)
        row["occ"] = 100 * sum(v[0] for v in base.values()) / len(base)
        if name in PRIMARY:
            row["external_q4"] = float(reference[name])
            if not 0 <= row["external_q4"] <= 100:
                raise ValueError("invalid external percentage")
            row["pp_vs_rounded_q4"] = row["raw"] - float(reference[name])
            if strict is not None:
                if name not in strict or prompts(strict[name]) != prompts(panel[name]):
                    raise ValueError("Q4 comparison requires the same input digests")
                q4 = checked(name, strict[name])
                average = 100 * sum(v[0] for v in q4.values()) / len(q4)
                if abs(average - row["external_q4"]) > 0.005001:
                    raise ValueError("Q4 reference does not reproduce the published percentage")
                row["paired_q4"] = pair(q4, chosen)
        stats[name] = row
    verdict = "needs_unrounded_paired_q4"
    if strict is not None:
        deltas = [stats[k]["paired_q4"]["pp"] for k in PRIMARY]
        verdict = "point_estimate_pass" if min(deltas) >= 0 and max(deltas) > 0 else "not_passed"
    return dict(
        metrics=stats,
        quality=verdict,
        below_rounded=[k for k in PRIMARY if stats[k]["pp_vs_rounded_q4"] < -0.00501],
    )
