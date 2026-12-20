import re
import json
import time
import shutil
import threading
import subprocess
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

from occ_distill.runtime.paths import ROOT, CONFIG_ROOT

METRICS = {}
BENCHMARKS = [
    (name, 100)
    for name in [
        "tinyArc",
        "tinyHellaswag",
        "tinyMMLU",
        "tinyTruthfulQA",
        "tinyWinogrande",
        "tinyGSM8k",
    ]
]
BENCHMARKS += [("RULER", 120), ("BFCL", 200), ("BFCL-Memory", 40), ("BrowseComp-Plus", 40)]
MODELS = ["OCC"] + [f"Group {i}" for i in range(8)]


def evaluation_progress(evaluation):
    subsets = json.loads((CONFIG_ROOT / "evaluation_subsets.json").read_text())
    bfcl_ids = {
        index
        for selection in subsets["bfcl_v4"]["categories"].values()
        for index in selection["test_ids"]
    }
    memory_ids = {
        index.replace("memory_", "memory_kv_", 1)
        for selection in subsets["bfcl_v4_memory"]["scenarios"].values()
        for index in selection["test_ids"]
    }
    prereq_ids = {
        index.replace("memory_", "memory_kv_", 1)
        for selection in subsets["bfcl_v4_memory"]["scenarios"].values()
        for index in selection["prerequisite_ids"]
    }
    search_ids = set(subsets["browsecomp_plus"]["test_ids"])
    counts = {
        (r["model"], r["suite"]): r["count"] for r in evaluation.get("summary", {}).get("rows", [])
    }
    prerequisites = {}

    for model in MODELS:
        folder = ROOT / "runs/evaluation" / model
        episodes = {p.stem for p in (folder / "episodes").glob("*.json")}

        for suite, ids in [("BFCL", bfcl_ids), ("BFCL-Memory", memory_ids)]:
            counts[model, suite] = max(counts.get((model, suite), 0), len(episodes & ids))

        search = {p.stem for p in (folder / "search-episodes").glob("*.json")}
        counts[model, "BrowseComp-Plus"] = max(
            counts.get((model, "BrowseComp-Plus"), 0), len(search & search_ids)
        )
        prerequisites[model] = len(episodes & prereq_ids)

    status = evaluation.get("status", {})
    message = status.get("message", "")
    match = re.search(r"^(?:Loading )?(OCC|Group [0-7])(?::| for benchmark)", message)
    active_model = match.group(1) if match else None
    active_suite = next((name for name, _ in reversed(BENCHMARKS) if f": {name}" in message), None)
    choices = re.search(r"scored (\d+)/(\d+) answer choices", message)

    if "memory" in message.lower():
        active_suite = "BFCL-Memory"
    elif "BrowseComp-Plus" in message:
        active_suite = "BrowseComp-Plus"
    elif "BFCL episodes" in message:
        active_suite = "BFCL"
    elif "GSM8k answers" in message:
        active_suite = "tinyGSM8k"
    elif choices:
        active_suite = evaluation.get("active_tiny_suite")
    elif status.get("suite") == "tiny" and active_model:
        active_suite = next(
            (name for name, _ in BENCHMARKS[:6] if counts.get((active_model, name), 0) < 100), None
        )
    elif status.get("suite") in {"ruler", "bfcl", "memory", "search"}:
        active_suite = {
            "ruler": "RULER",
            "bfcl": "BFCL",
            "memory": "BFCL-Memory",
            "search": "BrowseComp-Plus",
        }[status["suite"]]

    partial = re.search(r"(?:RULER|generated) (\d+)/(?:120|100)", message)

    if partial and active_model and active_suite:
        counts[active_model, active_suite] = max(
            counts.get((active_model, active_suite), 0), int(partial.group(1))
        )

    rows = []

    for suite, total in BENCHMARKS:
        cells = []

        for model in MODELS:
            done = min(total, counts.get((model, suite), 0))
            state = (
                "complete"
                if done == total
                else "running"
                if (model, suite) == (active_model, active_suite)
                else "partial"
                if done
                else "queued"
            )
            cell = {"model": model, "done": done, "total": total, "state": state}

            if choices and state == "running":
                cell.update(
                    work_done=int(choices.group(1)),
                    work_total=int(choices.group(2)),
                    work_unit="answer choices",
                )

            if suite == "BFCL-Memory":
                cell.update(
                    prerequisites_done=prerequisites[model], prerequisites_total=len(prereq_ids)
                )

            cells.append(cell)

        rows.append(
            {
                "suite": suite,
                "done": sum(c["done"] for c in cells),
                "total": total * len(MODELS),
                "cells": cells,
            }
        )

    totals = [
        {"model": model, "done": sum(row["cells"][i]["done"] for row in rows), "total": 1000}
        for i, model in enumerate(MODELS)
    ]

    return {"rows": rows, "models": totals, "done": sum(r["done"] for r in rows), "total": 9000}


def sample_metrics():
    global METRICS

    while True:
        try:
            query = "utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu"
            output = subprocess.check_output(
                ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).splitlines()[0]
            values = [float(value) for value in output.split(",")]
            METRICS = dict(
                zip(
                    [
                        "utilization",
                        "memory_used_mib",
                        "memory_total_mib",
                        "power_w",
                        "temperature_c",
                    ],
                    values,
                    strict=False,
                )
            )
            METRICS["disk_free_gib"] = shutil.disk_usage(ROOT).free / 2**30
            METRICS["time"] = time.time()
        except Exception as error:
            METRICS = {"error": type(error).__name__, "time": time.time()}

        time.sleep(3)


def snapshot():
    run = ROOT / "runs/current"
    state = (
        json.loads((run / "status.json").read_text())
        if (run / "status.json").exists()
        else {"stage": "Preparing environment"}
    )
    events = []

    if (run / "events.jsonl").exists():
        for line in (run / "events.jsonl").read_text().splitlines()[-6000:]:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    backup = (
        json.loads((run / "backup.json").read_text())
        if (run / "backup.json").exists()
        else {"status": "pending"}
    )
    logs = {}

    for name in ["install", "fetch", "prepare", "train", "eval", "latency"]:
        path = ROOT / "logs" / f"{name}.log"

        if path.exists():
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 4000))
                logs[name] = stream.read().decode(errors="replace")

    validation = {}

    for tag in ["initialized", "local-halfway", "local-complete"]:
        path = run / f"validation-{tag}.json"

        if path.exists():
            validation[tag] = json.loads(path.read_text())

    evaluation = {}

    for name in [
        "status",
        "summary",
        "latency",
        "backup",
        "throughput",
        "scheduler-update",
        "runtime-estimate",
    ]:
        path = ROOT / "runs/evaluation" / f"{name}.json"

        if path.exists():
            try:
                evaluation[name] = json.loads(path.read_text())

                if name == "latency":
                    for row in evaluation[name].get("rows", []) + evaluation[name].get(
                        "stability", []
                    ):
                        row.pop("inter_token_samples_ms", None)
            except json.JSONDecodeError:
                pass

    path = ROOT / "logs/eval.log"

    if path.exists():
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 4 * 1024**2))
            text = stream.read().decode(errors="replace")

        markers = list(re.finditer(r"Loading (OCC|Group [0-7]) for benchmark evaluation", text))

        if markers:
            text = text[markers[-1].end() :]
            tiny = re.findall(
                r'"message": "(?:OCC|Group [0-7]): (tiny[A-Za-z0-9]+), 100 fixed items"', text
            )

            if tiny:
                evaluation["active_tiny_suite"] = tiny[-1]

            rows = re.findall(r"ID: ([a-z_]+_\d+), Turn: (\d+), Step: (\d+)", text)
            latest = {}

            for name, turn, _step in rows:
                latest[name] = max(latest.get(name, 0), int(turn))

            evaluation["live_work"] = {
                "model": markers[-1].group(1),
                "multi_turn_requests_started": len(rows),
                "earlier_turns_finished": sum(latest.values()),
                "scope": "current worker session",
            }

    evaluation["progress"] = evaluation_progress(evaluation)

    return {
        "status": state,
        "metrics": METRICS,
        "events": events,
        "backup": backup,
        "logs": logs,
        "validation": validation,
        "evaluation": evaluation,
        "time": time.time(),
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        routes = {
            "/": ("index.html", "text/html"),
            "/app.js": ("app.js", "text/javascript"),
            "/style.css": ("style.css", "text/css"),
        }
        path = self.path.split("?")[0]

        if path == "/api/snapshot":
            data, kind = json.dumps(snapshot()).encode(), "application/json"
        elif path in routes:
            filename, kind = routes[path]
            data = (Path(__file__).parent / "static" / filename).read_bytes()
        else:
            self.send_error(404)

            return

        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Read-only OCC experiment tracker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18080)
    args = parser.parse_args()
    threading.Thread(target=sample_metrics, daemon=True).start()
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
