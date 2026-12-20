"""Numerical validation and paired metrics for the predeclared CV runs. No training or network."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
from cuda_run import ARMS, PANEL
from layout import GGUF, check, plan
from loop60 import PANEL as LOOP_PANEL
from loop60 import SIGNATURE, SIZES
from paired import Paired
from run import logp, positions, summarize
from tracking import HERE, PROTOCOL, sha, verify, write

FIELDS = ("kl", "last_kl", "accuracy", "decision_agreement", "nll", "top1_agreement")
LOOP_FIELDS = ("kl", "ce", "correct", "match", "content_kl")


def read(path):
    return json.loads(path.read_bytes())


def same(a, b):
    return math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10)


def rows(root, split):
    return [
        json.loads(s) for s in (root / (split + ".jsonl")).read_text(encoding="utf-8").splitlines()
    ]


def validate_panel(panel):
    check(set(panel) == {"screen", "holdout"}, "panel partitions")
    data = panel["screen"] + panel["holdout"]
    for field in ("uid", "prompt_sha256"):
        check(len({x[field] for x in data}) == 384, "duplicate or missing prompt")
    check(len({tuple(x["tokens"]) for x in data}) == 384, "duplicate token sequence")
    for group, n in (("screen", 16), ("holdout", 48)):
        check(
            sorted(Counter(x["task"] for x in panel[group]).values()) == [n] * 6,
            "unbalanced samples",
        )
        for r in panel[group]:
            check(
                4 <= len(r["tokens"]) <= 384 and all(0 <= i < 248320 for i in r["tokens"]),
                "invalid tokens",
            )
            check(
                len(set(r["choice_tokens"])) == r["n"] and 0 <= r["gold"] < r["n"], "answer label"
            )


def clouds(data, i):
    d = data / f"annenkov_cv_{i}"
    verify(d)
    f = read(d / "receipt.json")
    check(f["session"] == PROTOCOL["session"] and f["name"] == d.name, "run identity")
    check(f["params"]["training_steps"] == 0 and f["pid"] > 0, "not a frozen replay")
    anchor = data / "annenkov_cv_1"
    verify(anchor, full=False)
    original = read(anchor / "receipt.json")
    prefix, _, key = original["url"].rpartition("/")
    check(
        key == original["comet_key"]
        and re.fullmatch(r"https://www\.comet\.com/[a-zA-Z0-9_-]+/distill", prefix),
        "unverified workspace",
    )
    check(
        re.fullmatch(r"[a-f0-9]{32}", f["comet_key"]) and f["url"] == prefix + "/" + f["comet_key"],
        "experiment identity",
    )
    return d, f


def validate_rows(split, records, items, teacher, start):
    check(len(records) == len(items) == len(teacher), "wrong sample count")
    for step, (r, query, t) in enumerate(zip(records, items, teacher, strict=True), start):
        check(all(r[k] == query[k] == t[k] for k in ("uid", "task", "gold")), "unmatched reference")
        check(
            r["step"] == step and r["split"] == split and r["tokens"] == len(query["tokens"]),
            "step",
        )
        check(r["positions"] == positions(r["tokens"]), "wrong prefix positions")
        check(
            r["teacher"] == t["pred"] and all(0 <= j < 248320 for j in r["top"]), "teacher mismatch"
        )
        check(len(r["scores"]) == query["n"] and np.argmax(r["scores"]) == r["pred"], "choice")
        check(same(r["nll"], -logp(np.array(r["scores"]))[r["gold"]]), "NLL")
        check(
            len(r["kl_rows"]) == len(r["top"]) == 4 and min(r["kl_rows"]) >= -1e-10,
            "prefix count or sign",
        )
        check(same(r["kl"], mean(r["kl_rows"])), "KL")
        match = mean(j == k for j, k in zip(t["top"], r["top"], strict=True))
        check(same(r["top_agree"], match), "token prediction")
        r.update(
            last_kl=r["kl_rows"][-1],
            accuracy=100 * int(r["gold"] == r["pred"]),
            decision_agreement=100 * int(r["teacher"] == r["pred"]),
            top1_agreement=100 * match,
        )


def paired_effect(tool, arm, ref):
    effects = tool.difference(arm, ref, FIELDS)
    effects["choices"] = tool.choices(arm, ref)
    effects["robustness"] = tool.stability(arm, ref)
    effects["kl_by_prefix"] = [
        mean(a["kl_rows"][j] - b["kl_rows"][j] for a, b in zip(arm, ref, strict=True))
        for j in range(4)
    ]
    return effects


def summary(arm):
    result = summarize(arm)
    result["last_kl"] = mean(x["last_kl"] for x in arm)
    result["wins"] = sum(x["gold"] == x["pred"] for x in arm)
    result["n"] = len(arm)
    result["step"] = arm[-1]["step"]
    return result


def selection(data, meta):
    screens = []
    for i in (12, 13, 14, 15):
        d, receipt = clouds(data, i)
        params = receipt["params"]
        check(params["scope"] == "screen" and params["variant"] == ARMS[i], "wrong search set")
        check(not (d / "holdout.jsonl").exists(), "selection leakage")
        score = read(d / "results.json")
        check(set(score) == {"screen"}, "selection split")
        screens.append((ARMS[i], float(score["screen"]["overall"]["kl"]), params["model_sha256"]))
    best = min(screens, key=lambda s: s[1])
    sel = read(meta / "selection.json")
    check(
        sel["variant"] == best[0] and set(sel["screen"]) == {a for a, _, _ in screens},
        "incorrect screen winner",
    )
    for a, v, h in screens:
        check(
            same(v, sel["screen"][a]["screen_kl"]) and h == sel["screen"][a]["sha256"],
            "mismatched frozen scores",
        )
    d, receipt = clouds(data, 17)
    check(
        receipt["params"]["scope"] == "holdout"
        and receipt["params"]["model_sha256"] == best[2]
        and receipt["params"]["variant"] == best[0]
        and receipt["started"] >= sel["utc"],
        "wrong confirmation",
    )
    check(not (d / "screen.jsonl").exists(), "confirmation scope")
    return sel


def compare(data, meta, partial=False):
    check(sha(data / "panel.json") == PANEL, "panel checksum")
    panel = read(data / "panel.json")
    validate_panel(panel)
    src = GGUF(data / "OCC-4B-Q4_K_M.gguf")
    result = {"paired_to": "annenkov_cv_5", "protocol": sha(HERE / "protocol.json"), "arms": {}}
    known = {}
    ids = [2, 5, 18, *range(6, 16), 17]
    for i in ids:
        if partial and not (data / f"annenkov_cv_{i}" / "COMPLETE").exists():
            continue
        d, receipt = clouds(data, i)
        p = receipt["params"]
        if i == 17:
            result["selection"] = selection(data, meta)
        variant = ARMS[i] if i != 17 else result["selection"]["variant"]
        check(
            p["variant"] == variant
            and p["protocol"] == result["protocol"]
            and p["panel_sha256"] == PANEL,
            "wrong variant",
        )
        base = receipt if i == 2 else known[2]
        check(
            all(receipt[k] == base[k] for k in ("pid", "host"))
            and all(
                p[k] == base["params"][k]
                for k in (
                    "engine",
                    "n_gpu_layers",
                    "device",
                    "context",
                    "n_layers",
                    "use_mtp",
                    "positions_per_prompt",
                )
            ),
            "mixed backend",
        )
        check(
            p["engine"] == PROTOCOL["cpu_engine"] and p["context"] == 512 and not p["use_mtp"],
            "engine",
        )
        if i in (2, 5):
            check(
                PROTOCOL["sha256"]["BF16" if i == 2 else "Q4_K_M"] == p["model_sha256"],
                "reference digest",
            )
        if i != 2:
            _, cost = plan(src, variant)
            check(p["tensor_bytes"] == cost, "payload mismatch")
        known[i] = receipt
        splits = p["scope"].split(",")
        check(
            splits
            == (["screen", "holdout"] if i <= 11 else ["holdout"] if i == 17 else ["screen"]),
            "wrong samples",
        )
        item = dict(
            variant=variant,
            sha256=p["model_sha256"],
            tensor_bytes=p["tensor_bytes"],
            size=p["file_bytes"],
            mtp=p["mtp_layers"],
            url=receipt["url"],
            seal=read(d / "COMPLETE")["manifest"],
        )
        summary_file = read(d / "results.json")
        step = 1
        for split in splits:
            v = rows(d, split)
            t = rows(data / "annenkov_cv_2", split)
            validate_rows(split, v, panel[split], t, step)
            if i == 2:
                check(
                    all(x["kl"] == 0 and x["top_agree"] == 1 for x in v), "teacher self divergence"
                )
            if i == 18:
                check(p["model_sha256"] == read(data / "text.json")["sha256"], "text-only identity")
                item["exact"] = sum(x["exact"] for x in v)
            for k, value in summarize(v).items():
                check(same(value, summary_file[split]["overall"][k]), "inconsistent logged result")
            item[split] = dict(
                overall=summary(v),
                by_task={
                    t: summary([r for r in v if r["task"] == t])
                    for t in sorted({r["task"] for r in v})
                },
            )
            step += len(v)
        check(step - 1 == p["questions"], "incomplete budget")
        result["arms"][i] = item
    for split in ["screen", "holdout"]:
        if 5 not in known:
            continue
        tool = Paired(panel[split])
        aligned = {}
        for i in known:
            if split not in result["arms"][i]:
                continue
            r = rows(data / f"annenkov_cv_{i}", split)
            validate_rows(split, r, panel[split], rows(data / "annenkov_cv_2", split), r[0]["step"])
            aligned[i] = r
        for i, v in aligned.items():
            current = result["arms"][i][split]
            current["vs_release"] = paired_effect(tool, v, aligned[5])
            current["vs_teacher"] = tool.choices(v, aligned[2])
    if not partial:
        check(
            set(known) == set(ids) and read(meta / "GGUF_COMPLETE")["runs"] == sorted(ids),
            "coverage",
        )
    return result


def all_matched(match, n):
    """A float32 mean of n ones can round down by one FP32 step on GPU."""
    return (
        0 < n <= 1124
        and math.isclose(match, 1.0, rel_tol=0.0, abs_tol=float(np.finfo(np.float32).eps))
        and round(match * n) == n
    )


def transfer(data):
    d, rec = clouds(data, 16)
    params = rec["params"]
    check(
        params["checkpoint"] == SIGNATURE
        and sha(data / "loop-panel.json") == LOOP_PANEL == params["panel"],
        "Loop-60 checkpoint",
    )
    panel = read(data / "loop-panel.json")
    controls = {x["id"]: x for x in panel}
    check(len(controls) == 30 and len(set(x["sha"] for x in panel)) == 30, "control identity")
    raw = read(d / "results.json")
    check(raw["payload"] == SIZES and set(raw["rows"]) == set(SIZES), "different treatment")
    ref = raw["rows"]["Ref60"]
    check(
        len(ref) == 30
        and sum(x["n"] for x in ref) == 1124
        and set(controls) == {x["uid"] for x in ref},
        "replay count",
    )
    check(sorted(Counter(x["task"] for x in ref).values()) == [6] * 5, "task coverage")
    paired = Paired(ref)
    delta = mean(abs(x["ce"] - x["prior_ce"]) for x in ref)
    check(
        delta < 0.25 and all(x["kl"] == 0 and all_matched(x["match"], x["n"]) for x in ref),
        "reference drift",
    )
    out = dict(
        mae=delta,
        max_abs_ce=max(abs(x["ce"] - x["prior_ce"]) for x in ref),
        url=rec["url"],
        seal=read(d / "COMPLETE")["manifest"],
        arms={},
    )
    for key, items in raw["rows"].items():
        paired.validate(items)
        for x in items:
            ctrl = controls[x["uid"]]
            check(
                x["n"] == len(ctrl["positions"])
                and x["task"] == ctrl["domain"]
                and same(x["prior_ce"], ctrl["prior_ce"]),
                "unmatched loop units",
            )
        available = [field for field in LOOP_FIELDS if all(x[field] is not None for x in items)]
        agg = {field: mean(x[field] for x in items) for field in available}
        agg["token_weighted_ce"] = sum(x["ce"] * x["n"] for x in items) / 1124
        agg["token_weighted_kl"] = sum(x["kl"] * x["n"] for x in items) / 1124
        agg["n_content_rows"] = sum(x["content_kl"] is not None for x in items)
        agg["tensor_bytes"] = SIZES[key]
        item = dict(
            overall=agg,
            vs_release=paired.difference(items, raw["rows"]["release"], available),
            vs_reference=paired.difference(items, ref, available),
            robustness=paired.stability(items, raw["rows"]["release"]),
        )
        if "content_kl" not in available:

            def kept(a):
                return [x for x in a if x["content_kl"] is not None]

            sub = kept(items)
            control = kept(raw["rows"]["release"])
            agg["content_kl"] = mean(x["content_kl"] for x in sub)
            item["vs_release"].update(Paired(sub).difference(sub, control, ["content_kl"]))
        out["arms"][key] = item
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("series", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    res = compare(args.data, args.series, args.partial)
    if not args.partial or (args.data / "annenkov_cv_16/COMPLETE").is_file():
        res["loop60"] = transfer(args.data)
    print(write(args.output, res))
