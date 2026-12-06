"""OCC's native XML tool format connected to the pinned BFCL environment and checkers."""

import os
import re
import sys
import json
import time
import types
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor, as_completed

from occ_distill.runtime.io import atomic_json as atomic
from occ_distill.runtime.paths import VENDOR_ROOT
from occ_distill.evaluation.common import OUTPUT, SUBSETS, progress, save_result

VENDOR = VENDOR_ROOT / "gorilla/berkeley-function-call-leaderboard"
sys.path.insert(0, str(VENDOR))
os.environ["BFCL_PROJECT_ROOT"] = str(OUTPUT / "bfcl-runtime")
# The upstream registry imports every vendor SDK. A local registry supplies AST name handling.
registry = types.ModuleType("bfcl_eval.constants.model_config")
registry.MODEL_CONFIG_MAPPING = {
    name: types.SimpleNamespace(underscore_to_dot=False, is_fc_model=True)
    for name in ["mtai-occ", *[f"mtai-g{i}" for i in range(8)]]
}
sys.modules[registry.__name__] = registry

from bfcl_eval.utils import (
    load_dataset_entry,
    load_ground_truth_entry,
    populate_initial_settings_for_memory_test_cases,
)
from bfcl_eval.constants.enums import Language, ReturnFormat
from bfcl_eval.model_handler.utils import _cast_to_openai_type
from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
from bfcl_eval.eval_checker.eval_runner import (
    _evaluate_single_ast_entry,
    _evaluate_single_agentic_entry,
    _evaluate_single_relevance_entry,
    _evaluate_single_multi_turn_entry,
)
from bfcl_eval.model_handler.base_handler import BaseHandler

from occ_distill.evaluation.tools import parse_tools as parse_tools


class OCCHandler(BaseHandler):
    def __init__(self, broker, model_name):
        super().__init__(
            model_name=model_name, registry_name=model_name, temperature=0, is_fc_model=True
        )
        self.broker = broker
        self.schemas = {}

    def _pre_query_processing_FC(self, inference_data, test_entry):
        return {"messages": [], "entry_id": test_entry["id"]}

    def _compile_tools(self, inference_data, test_entry):
        self.schemas.update({f["name"]: f for f in test_entry["function"]})
        functions = deepcopy(test_entry["function"])

        for function in functions:
            function["parameters"]["type"] = "object"
            function["parameters"]["properties"] = _cast_to_openai_type(
                function["parameters"]["properties"], GORILLA_TO_OPENAPI
            )

        inference_data["tools"] = [{"type": "function", "function": f} for f in functions]

        return inference_data

    def add_first_turn_message_FC(self, inference_data, first_turn_message):
        inference_data["messages"].extend(deepcopy(first_turn_message))

        return inference_data

    _add_next_turn_user_message_FC = add_first_turn_message_FC

    def _query_FC(self, inference_data):
        start = time.perf_counter()
        response = self.broker.submit(
            inference_data["messages"], tools=inference_data["tools"], max_new=2048
        )
        inference_data["inference_input_log"] = deepcopy(inference_data["messages"])

        return response, time.perf_counter() - start

    def _parse_query_response_FC(self, api_response):
        return {
            "model_responses": api_response["text"],
            "input_token": api_response["input_tokens"],
            "output_token": api_response["output_tokens"],
        }

    def _add_assistant_message_FC(self, inference_data, model_response_data):
        text = model_response_data["model_responses"]

        try:
            calls = parse_tools(text, self.schemas)
        except (ValueError, KeyError, TypeError):
            calls = []

        if calls:
            message = {
                "role": "assistant",
                "content": text.split("<tool_call>")[0],
                "tool_calls": [{"type": "function", "function": c} for c in calls],
            }
        else:
            message = {"role": "assistant", "content": text}

        inference_data["messages"].append(message)

        return inference_data

    def _add_execution_results_FC(self, inference_data, execution_results, model_response_data):
        for result in execution_results:
            inference_data["messages"].append({"role": "tool", "content": result})

        return inference_data

    def decode_ast(self, result, language=None, has_tool_call_tag=False):
        return [{call["name"]: call["arguments"]} for call in parse_tools(result, self.schemas)]

    def decode_execute(self, result, has_tool_call_tag=False):
        output = []

        for call in parse_tools(result, self.schemas):
            name, arguments = call["name"], call["arguments"]

            if name not in self.schemas or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.]*", name):
                raise ValueError(f"Unknown tool: {name}")

            if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", key) for key in arguments):
                raise ValueError("Invalid argument name")
            # Arguments are JSON values rendered as Python literals for the official simulator.
            output.append(
                name + "(" + ", ".join(f"{key}={value!r}" for key, value in arguments.items()) + ")"
            )

        return output


def run_episode(broker, model_name, entry, category, truth=None):
    registry_name = "mtai-occ" if model_name == "OCC" else "mtai-g" + model_name.split()[-1]
    folder = OUTPUT / model_name / "episodes"
    path = folder / (entry["id"] + ".json")

    if path.exists():
        return json.loads(path.read_text())

    original = deepcopy(entry)
    handler = OCCHandler(broker, registry_name)
    response, metadata = handler.inference(entry, include_input_log=True, exclude_state_log=False)

    if "prereq" in category:
        check = {"valid": None}
    elif category.startswith("multi_turn"):
        check = _evaluate_single_multi_turn_entry(
            handler, entry["id"], response, truth, original, registry_name, category
        )
    elif category == "memory_kv":
        check = _evaluate_single_agentic_entry(
            handler, entry["id"], response, truth, original, registry_name, category
        )
    elif category == "irrelevance":
        check = _evaluate_single_relevance_entry(
            handler, entry["id"], response, original, registry_name, category
        )
    else:
        check = _evaluate_single_ast_entry(
            handler,
            entry["id"],
            response,
            truth,
            original,
            registry_name,
            category,
            Language.PYTHON,
            ReturnFormat.PYTHON,
        )

    record = dict(
        id=entry["id"],
        category=category,
        score=float(check["valid"]) if check["valid"] is not None else None,
        response=response,
        metadata=metadata,
        checker=check,
    )
    atomic(path, record)

    return record


def run_bfcl(broker, model_name):
    if not (OUTPUT / model_name / "BFCL.json").exists():
        progress(f"{model_name}: executing 200 BFCL episodes, up to 64 requests per GPU batch")
        jobs = []

        for category, selection in SUBSETS["bfcl_v4"]["categories"].items():
            entries = {row["id"]: row for row in load_dataset_entry(category)}
            truths = (
                {}
                if category == "irrelevance"
                else {row["id"]: row["ground_truth"] for row in load_ground_truth_entry(category)}
            )

            for index in selection["test_ids"]:
                jobs.append((entries[index], category, truths.get(index)))

        results = []

        with ThreadPoolExecutor(max_workers=128) as pool:
            futures = [pool.submit(run_episode, broker, model_name, *job) for job in jobs]

            for future in as_completed(futures):
                results.append(future.result())
                progress(f"{model_name}: BFCL {len(results)}/200 episodes")

        assert len(results) == 200
        save_result(model_name, "BFCL", results)


def run_memory(broker, model_name):
    if (OUTPUT / model_name / "BFCL-Memory.json").exists():
        return

    progress(f"{model_name}: building five independent BFCL memory histories")
    entries = load_dataset_entry("memory_kv", include_prereq=True)
    entries = populate_initial_settings_for_memory_test_cases(
        entries, OUTPUT / model_name / "memory-state"
    )
    entries = {row["id"]: row for row in entries}
    truths = {
        row["id"].replace("memory_", "memory_kv_"): row["ground_truth"]
        for row in load_ground_truth_entry("memory_kv")
    }

    def scenario_job(scenario, selection):
        for index in selection["prerequisite_ids"]:
            index = index.replace("memory_", "memory_kv_", 1)
            run_episode(broker, model_name, entries[index], "memory_kv_prereq")
            progress(f"{model_name}: completed memory prerequisite {index}")

        indices = [index.replace("memory_", "memory_kv_", 1) for index in selection["test_ids"]]

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(
                    run_episode, broker, model_name, entries[index], "memory_kv", truths[index]
                )
                for index in indices
            ]
            records = [future.result() for future in futures]

        for record in records:
            record["scenario"] = scenario

        return records

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [
            pool.submit(scenario_job, name, selection)
            for name, selection in SUBSETS["bfcl_v4_memory"]["scenarios"].items()
        ]
        results = [record for future in futures for record in future.result()]

    assert len(results) == 40
    save_result(model_name, "BFCL-Memory", results)
