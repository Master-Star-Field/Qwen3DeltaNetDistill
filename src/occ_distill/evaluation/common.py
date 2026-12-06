import json
import time
import queue
import threading
from concurrent.futures import Future

import numpy as np

from occ_distill.runtime.io import atomic_json as atomic
from occ_distill.runtime.paths import ROOT, CONFIG_ROOT
from occ_distill.evaluation.batching import select_batch

OUTPUT = ROOT / "runs/evaluation"
LOCK = json.loads((CONFIG_ROOT / "sources.lock.json").read_text())
SUBSETS = json.loads((CONFIG_ROOT / "evaluation_subsets.json").read_text())
SUMMARY_LOCK = threading.Lock()


def progress(message, **extra):
    value = dict(stage="Benchmark evaluation", message=message, time=time.time(), **extra)
    atomic(OUTPUT / "status.json", value)
    print(json.dumps(value), flush=True)


def save_result(model, suite, records, score=None, **extra):
    path = OUTPUT / model / f"{suite}.json"

    if score is None:
        score = sum(float(r["score"]) for r in records) / len(records)

    atomic(
        path,
        dict(model=model, suite=suite, count=len(records), score=score, records=records, **extra),
    )
    from occ_distill.runtime.tracking import log

    log({"kind": f"{model}/{suite}", "score": score, "count": len(records)})

    with SUMMARY_LOCK:
        rows = []
        observations = {}

        for result in sorted(OUTPUT.glob("*/*.json")):
            data = json.loads(result.read_text())

            if {"model", "suite", "score", "count"} <= data.keys():
                row = {k: data[k] for k in ["model", "suite", "score", "count"]}
                row["irt_plus_plus"] = data.get("irt_plus_plus")
                rows.append(row)
                observations[(data["model"], data["suite"])] = data["records"]

        baseline = {r["suite"]: r["score"] for r in rows if r["model"] == "OCC"}

        for row in rows:
            row["delta"] = (
                row["score"] - baseline[row["suite"]] if row["suite"] in baseline else None
            )
            original = observations.get(("OCC", row["suite"]))

            if original and row["model"] != "OCC":
                reference = {str(r["id"]): float(r["score"]) for r in original}
                current = observations[(row["model"], row["suite"])]
                assert {str(r["id"]) for r in current} == set(reference)

                if row["suite"] == "BFCL-Memory":
                    scenarios = sorted({r["scenario"] for r in current})
                    differences = [
                        np.mean(
                            [
                                r["score"] - reference[str(r["id"])]
                                for r in current
                                if r["scenario"] == name
                            ]
                        )
                        for name in scenarios
                    ]
                    row["uncertainty_unit"] = "five memory scenarios"
                else:
                    differences = [r["score"] - reference[str(r["id"])] for r in current]
                    row["uncertainty_unit"] = "paired examples"

                samples = (
                    np.random.default_rng(2926)
                    .choice(differences, size=(10000, len(differences)))
                    .mean(1)
                )
                row["paired_delta_ci95"] = np.percentile(samples, [2.5, 97.5]).tolist()

        atomic(OUTPUT / "summary.json", dict(rows=rows, time=time.time()))


class GenerationBroker:
    """Concurrent tool environments share one GPU batch executor."""

    def __init__(
        self, engine, tokenizer, batch_size=64, padded_token_budget=786432, model_name=None
    ):
        self.engine, self.tokenizer = engine, tokenizer
        self.model_name = model_name
        self.batch_size = batch_size
        self.padded_token_budget = padded_token_budget
        self.queue = queue.Queue()
        self.thread = threading.Thread(target=self.worker, daemon=True)
        self.thread.start()

    def submit(self, messages, tools=None, max_new=1024, context_limit=65536):
        prompt = self.tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = self.tokenizer(prompt, add_special_tokens=False).input_ids

        if len(ids) + max_new > context_limit:
            max_new = context_limit - len(ids)

        if max_new <= 0:
            return {
                "text": "",
                "input_tokens": len(ids),
                "output_tokens": 0,
                "truncated": True,
                "stop_reason": "context_limit",
            }

        future = Future()
        self.queue.put((ids, max_new, future))

        return future.result()

    def worker(self):
        while True:
            first = self.queue.get()

            if first is None:
                return

            requests = [first]
            deadline = time.monotonic() + 0.08

            while len(requests) < 4 * self.batch_size:
                try:
                    requests.append(self.queue.get(timeout=max(0.001, deadline - time.monotonic())))
                except queue.Empty:
                    break

            requests, deferred = select_batch(requests, self.batch_size, self.padded_token_budget)

            for request in deferred:
                self.queue.put(request)

            try:
                prompts = [r[0] for r in requests]
                max_new = max(r[1] for r in requests)
                started = time.perf_counter()
                outputs = self.engine.generate(
                    prompts, max_new, self.tokenizer.pad_token_id, {self.tokenizer.eos_token_id}
                )
                elapsed = time.perf_counter() - started
                observation = {
                    "model": self.model_name,
                    "batch_size": len(prompts),
                    "input_tokens": sum(map(len, prompts)),
                    "output_tokens": sum(map(len, outputs)),
                    "seconds": elapsed,
                    "output_tokens_per_second": sum(map(len, outputs)) / elapsed,
                    "maximum_prompt_tokens": max(map(len, prompts)),
                    "time": time.time(),
                    "padded_input_tokens": len(prompts) * max(map(len, prompts)),
                    "scheduler": "prompt_length_buckets",
                }
                atomic(OUTPUT / "throughput.json", observation)

                with (OUTPUT / "batch-history.jsonl").open("a") as stream:
                    stream.write(json.dumps(observation) + "\n")

                for request, output in zip(requests, outputs, strict=False):
                    ids, limit, future = request
                    output = output[:limit]
                    text = self.tokenizer.decode(output, skip_special_tokens=True)
                    future.set_result(
                        {
                            "text": text,
                            "input_tokens": len(ids),
                            "output_tokens": len(output),
                            "truncated": len(output) == limit
                            and output[-1] != self.tokenizer.eos_token_id,
                        }
                    )
            except BaseException as error:
                for _, _, future in requests:
                    future.set_exception(error)

    def close(self):
        self.queue.put(None)
        self.thread.join()
