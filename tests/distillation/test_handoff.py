"""Check portability, comparison completeness and tracker behavior without a GPU."""

import os
import sys
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest
from occ_distill.web import server
from occ_distill.training import checkpoints
from occ_distill.runtime.io import atomic_json
from occ_distill.runtime.paths import CONFIG_ROOT
from occ_distill.evaluation.tools import parse_tools
from occ_distill.evaluation.protocol import (
    MODELS,
    SUITE_RESULTS,
    suite_complete,
    require_all_scores,
)


def test_configuration_has_exact_token_budgets_and_model_matrix():
    training = json.loads((CONFIG_ROOT / "training.json").read_text())
    mixture = training["training"]["mixture"]
    assert sum(row["training_token_quota"] for row in mixture) == 8_000_000
    assert sum(row["validation_token_quota"] for row in mixture) == 128_000
    assert sum(row["prediction_matching_token_quota"] for row in mixture) == 1_000_000
    assert len(MODELS) * sum(sum(counts.values()) for counts in SUITE_RESULTS.values()) == 9_000
    evaluation = json.loads((CONFIG_ROOT / "evaluation.json").read_text())
    assert evaluation["suite_order"] == list(SUITE_RESULTS)
    assert evaluation["latency"]["models"] == ["OCC", "Group 0"]


def test_relocated_checkpoint_uses_current_work_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints, "ROOT", tmp_path)
    folder = tmp_path / "checkpoints/initialized"
    folder.mkdir(parents=True)
    (folder / "READY").touch()
    (folder / "training.pt").touch()
    atomic_json(
        folder.parent / "latest.json", {"path": "/previous/machine/checkpoints/initialized"}
    )
    assert checkpoints.resolve_checkpoint() == folder
    (folder / "READY").unlink()
    with pytest.raises(FileNotFoundError, match="completed checkpoint"):
        checkpoints.resolve_checkpoint()


def test_latency_requires_every_model_and_benchmark(tmp_path):
    for model in MODELS:
        for counts in SUITE_RESULTS.values():
            for benchmark, count in counts.items():
                records = [{"id": i, "score": 1.0} for i in range(count)]
                atomic_json(
                    tmp_path / model / f"{benchmark}.json",
                    {"model": model, "suite": benchmark, "count": count, "records": records},
                )
    require_all_scores(tmp_path)
    path = tmp_path / "Group 7/BFCL.json"
    data = json.loads(path.read_text())
    data["records"][-1]["id"] = data["records"][0]["id"]
    atomic_json(path, data)
    assert not suite_complete(tmp_path, "Group 7", "bfcl")
    with pytest.raises(RuntimeError, match="Group 7/bfcl"):
        require_all_scores(tmp_path)


def test_atomic_json_handles_concurrent_status_writers(tmp_path):
    path = tmp_path / "status.json"
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda value: atomic_json(path, {"value": value}), range(100)))
    assert json.loads(path.read_text())["value"] in range(100)
    assert list(tmp_path.iterdir()) == [path]


def test_native_tool_arguments_follow_schema_types():
    schema = {
        "add": {
            "parameters": {"properties": {"a": {"type": "integer"}, "label": {"type": "string"}}}
        }
    }
    text = (
        "<tool_call><function=add><parameter=a>37</parameter>"
        "<parameter=label>0012</parameter></function></tool_call>"
    )
    assert parse_tools(text, schema) == [{"name": "add", "arguments": {"a": 37, "label": "0012"}}]


def test_tracker_counts_selected_episodes_and_all_ninety_cells(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    subsets = json.loads((CONFIG_ROOT / "evaluation_subsets.json").read_text())
    selected = next(iter(subsets["bfcl_v4"]["categories"].values()))["test_ids"][0]
    folder = tmp_path / "runs/evaluation/OCC/episodes"
    folder.mkdir(parents=True)
    (folder / f"{selected}.json").write_text("{}")
    (folder / "irrelevant.json").write_text("{}")
    progress = server.evaluation_progress({"status": {"message": "OCC: BFCL 1/200 episodes"}})
    assert len(progress["rows"]) == 10
    assert sum(len(row["cells"]) for row in progress["rows"]) == 90
    assert progress["done"] == 1
    assert progress["total"] == 9000
    bfcl = next(row for row in progress["rows"] if row["suite"] == "BFCL")
    assert bfcl["cells"][0]["state"] == "running"


def test_cli_and_tracker_use_explicit_workdir_without_cuda(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "occ_distill", "--workdir", str(tmp_path), "tracker", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--port" in result.stdout
    assert (tmp_path / "logs/tracker.log").exists()
    result = subprocess.run(
        [sys.executable, "-c", "from occ_distill.runtime.paths import ROOT; print(ROOT)"],
        env={**os.environ, "OCC_DISTILL_WORKDIR": str(tmp_path)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == str(tmp_path)


def test_ruler_retains_official_prefix_after_assistant_boundary():
    from types import SimpleNamespace

    from occ_distill.evaluation.prompts import ruler_prompt

    class Tokenizer:
        def apply_chat_template(self, messages, **options):
            assert messages == [{"role": "user", "content": "Find the keys."}]
            assert options == {
                "tokenize": False,
                "add_generation_prompt": True,
                "enable_thinking": False,
            }
            return "user:Find the keys.\nassistant:"

        def __call__(self, text, **options):
            assert options == {"add_special_tokens": False}
            assert text == "user:Find the keys.\nassistant:The keys are: "
            return SimpleNamespace(input_ids=[17, 18])

    assert ruler_prompt(
        Tokenizer(), {"input": "Find the keys.", "answer_prefix": "  The keys are: "}
    ) == [17, 18]


def test_fetch_help_finishes_without_loading_download_dependencies(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "occ_distill", "--workdir", str(tmp_path), "fetch", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "occ-distill fetch" in result.stdout
    assert list(tmp_path.iterdir()) == []


def test_overlap_filter_decodes_browsecomp_queries():
    import base64
    import hashlib

    from occ_distill.data.decontamination import CANARY, browsecomp_query

    query = "Synthetic overlap-check question, unrelated to benchmark content."
    key = hashlib.sha256(CANARY.encode()).digest()
    encoded = base64.b64encode(
        bytes(value ^ key[index % len(key)] for index, value in enumerate(query.encode()))
    ).decode()
    assert browsecomp_query(encoded) == query
