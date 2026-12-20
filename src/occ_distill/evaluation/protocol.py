"""The fixed comparison matrix and completion checks, independent of CUDA."""

import json

MODELS = ["OCC", *[f"Group {group}" for group in range(8)]]
TINY_TASKS = [
    "tinyArc",
    "tinyHellaswag",
    "tinyMMLU",
    "tinyTruthfulQA",
    "tinyWinogrande",
    "tinyGSM8k",
]
SUITE_RESULTS = {
    "tiny": dict.fromkeys(TINY_TASKS, 100),
    "ruler": {"RULER": 120},
    "bfcl": {"BFCL": 200},
    "memory": {"BFCL-Memory": 40},
    "search": {"BrowseComp-Plus": 40},
}


def suite_complete(output, model, suite):
    for benchmark, count in SUITE_RESULTS[suite].items():
        path = output / model / f"{benchmark}.json"

        if not path.exists():
            return False

        data = json.loads(path.read_text())
        records = data.get("records", [])

        if (
            data.get("model") != model
            or data.get("suite") != benchmark
            or data.get("count") != count
            or len(records) != count
            or len({str(record["id"]) for record in records}) != count
        ):
            return False

    return True


NON_AGENT_SUITES = ("tiny", "ruler")


def require_all_scores(output, suites=SUITE_RESULTS, models=MODELS):
    pending = [
        f"{model}/{suite}"
        for suite in suites
        for model in models
        if not suite_complete(output, model, suite)
    ]

    if pending:
        raise RuntimeError("Finish benchmark scores before latency: " + ", ".join(pending))
