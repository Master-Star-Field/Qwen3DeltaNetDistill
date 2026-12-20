"""Verified paired output of the prepared Candidate B transfer. No selection on the replay rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from candidate_plan import KEYS, PANEL, job, run_name
from candidate_transfer import PLAN_SHA
from compare import clouds, same
from layout import check
from paired import Paired
from tracking import sha, write

FIELDS = ("kl", "content_kl", "ce", "match", "correct")


def effects(data):
    plan = data / "prepared-b/b-plan.json"
    check(sha(plan) == PLAN_SHA and sha(data / "b-panel.json") == PANEL, "plan identity")
    totals = json.loads(plan.read_bytes())["tensor_bytes_with_router"]
    inputs = json.loads((data / "b-panel.json").read_bytes())
    panels = {p: {r["id"]: r for r in rows} for p, rows in inputs.items()}
    new = {}
    identity = {}
    worker = None
    urls = {}
    for i, tag in enumerate(KEYS, 19):
        root, rec = clouds(data, i)
        current = rec["host"], rec["pid"], rec["params"]["device"]
        if worker is None:
            worker = current
        check(current == worker and rec["name"] == run_name(tag), "device or process changed")
        params = rec["params"]
        check(
            params["config_sha256"] == sha(plan.parent / (run_name(tag) + ".json"))
            and params["plan_sha256"] == PLAN_SHA
            and params["panel_sha256"] == PANEL,
            "configuration",
        )
        read = json.loads((root / "results.json").read_bytes())
        check(read["config"] == job(tag, totals) and params["variant"] == tag, "variant")
        urls[tag] = rec["url"]
        for split, step in (("replay", 30), ("new", 90)):
            block = read["scores"][split]
            r = block["rows"]
            check(
                len(r) == len(panels[split])
                and {v["uid"] for v in r} == set(panels[split])
                and block["step"] == step,
                "split or step mismatch",
            )
            for v in r:
                q = panels[split][v["uid"]]
                check(
                    q["domain"] == v["task"] and len(q["positions"]) == v["n"], "answer alignment"
                )
                check(
                    sum(q["tokens"][j + 1] != 248046 for j in q["positions"]) == v["n_content"],
                    "content count",
                )
                check(
                    -0.0001 <= v["kl"] and 0 <= v["match"] <= 1 and 0 <= v["correct"] <= 1,
                    "metric range",
                )
            for k in FIELDS:
                check(
                    same(
                        mean(x[k] for x in r if x[k] is not None), block["metrics"][split + "/" + k]
                    ),
                    "logged metric",
                )
            if split == "new":
                new[tag] = r
            elif tag in ("NativeB", "B"):
                identity[tag] = mean(
                    abs(x["ce"] - panels["replay"][x["uid"]]["prior"][tag]) for x in r
                )
                check(identity[tag] < 0.15, "failed anchor")
    check(len(set(urls.values())) == len(KEYS), "reused online experiment")
    paired = Paired(new["B"])
    result = {}
    for tag in KEYS:
        records = new[tag]
        control = job(tag, totals)["control"]
        base = next((k for k in KEYS if run_name(k) == control), tag)
        result[tag] = dict(
            name=run_name(tag),
            url=urls[tag],
            control=base,
            payload=totals[tag],
            overall={f: mean(x[f] for x in records) for f in FIELDS},
            vs_control=paired.difference(records, new[base], FIELDS),
            vs_packed=paired.difference(records, new["B"], FIELDS),
            by_task=paired.stability(records, new["B"]),
        )
    interaction = interaction_contrast(paired, new)
    return dict(anchors=identity, arms=result, interaction=interaction)


def interaction_contrast(paired, new):
    """Marginal change of adding V16 in the presence versus absence of Down16."""
    for name in ("B", "Protect", "V16", "Down16"):
        paired.validate(new[name])

    def subtract(a, b):
        return [
            dict(uid=left["uid"], task=left["task"], **{k: left[k] - right[k] for k in FIELDS})
            for left, right in zip(new[a], new[b], strict=True)
        ]

    return paired.difference(subtract("Protect", "Down16"), subtract("V16", "B"), FIELDS)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    print(write(args.output, effects(args.data)))
