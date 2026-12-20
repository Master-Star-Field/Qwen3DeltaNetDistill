import gc
import json
import time
import hashlib
import argparse

import numpy as np

import torch

from transformers import AutoTokenizer

from occ_distill.runtime.io import atomic_json as atomic
from occ_distill.runtime.events import ROOT
from occ_distill.runtime.tracking import log
from occ_distill.evaluation.engine import Engine

OUTPUT = ROOT / "runs/evaluation"


def status(message, **extra):
    record = dict(stage="Latency measurements", message=message, time=time.time(), **extra)
    atomic(OUTPUT / "status.json", record)
    print(json.dumps(record), flush=True)


@torch.inference_mode()
def measure(engine, prompts, tokenizer, count, repeats):
    logits = engine.prefill(prompts, count, tokenizer.pad_token_id)
    engine.capture()
    token = logits.argmax(-1)[:, None]

    for _ in range(8):
        token = engine.step(token).argmax(-1)[:, None]

    torch.cuda.synchronize()
    ttft, intervals, durations = [], [], []
    torch.cuda.reset_peak_memory_stats()
    finite = True

    for _repeat in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        logits = engine.prefill(prompts, count, tokenizer.pad_token_id)
        token = logits.argmax(-1)[:, None]
        torch.cuda.synchronize()
        ttft.append(1000 * (time.perf_counter() - start))
        generated = []
        start_decode = time.perf_counter()

        for _ in range(count - 1):
            start = time.perf_counter()
            logits = engine.step(token)
            token = logits.argmax(-1)[:, None]
            torch.cuda.synchronize()
            intervals.append(1000 * (time.perf_counter() - start))
            generated.append(token.clone())

        durations.append(time.perf_counter() - start_decode)
        finite &= bool(torch.isfinite(logits).all())

    return {
        "ttft_p50_ms": float(np.median(ttft)),
        "ttft_p95_ms": float(np.percentile(ttft, 95)),
        "itl_p50_ms": float(np.median(intervals)),
        "itl_p95_ms": float(np.percentile(intervals, 95)),
        "decode_tokens_per_second": repeats * len(prompts) * (count - 1) / sum(durations),
        "ttft_samples_ms": ttft,
        "inter_token_samples_ms": intervals,
        "repetitions": repeats,
        "generated_tokens_per_request": count,
        "finite_final_logits": finite,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        **engine.state.memory(len(prompts[0]) + count - 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint", default=str(ROOT / "checkpoints/prediction-group-7-complete")
    )
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--models", default="OCC,0")
    parser.add_argument("--non-agent", action="store_true")
    args = parser.parse_args()
    from occ_distill.evaluation.protocol import SUITE_RESULTS, NON_AGENT_SUITES, require_all_scores

    models = args.models.split(",")
    if set(models) - {"OCC", "0", "Full"}:
        parser.error("Latency accepts OCC, group 0, and Full.")
    evaluated_models = models if "Full" in models else None

    if evaluated_models is not None:
        require_all_scores(OUTPUT, NON_AGENT_SUITES if args.non_agent else SUITE_RESULTS, models)
    elif args.non_agent:
        require_all_scores(OUTPUT, NON_AGENT_SUITES)
    else:
        require_all_scores(OUTPUT)

    if args.repeats < 1:
        parser.error("--repeats must be positive.")

    from occ_distill.runtime.provenance import record_evaluation

    record_evaluation(args.checkpoint, args.models.split(","))
    torch.set_num_threads(8)
    torch.manual_seed(2926)
    tokenizer = AutoTokenizer.from_pretrained((ROOT / "runs/model-path.txt").read_text().strip())
    records = [json.loads(line) for line in (ROOT / "data/test.jsonl").read_text().splitlines()]
    pool = [token for row in records for token in row["ids"]]
    path = OUTPUT / "latency.json"
    results = json.loads(path.read_text()) if path.exists() else {"rows": [], "stability": []}
    results["protocol"] = {
        "weights": "BF16",
        "recurrent_state": "FP32",
        "runtime": "PyTorch SDPA, native FLA GDN, replacement FP32 state, CUDA graphs for decode",
        "warmup": "One complete prefill, graph capture, eight decode steps per configuration",
        "timing": (
            "Synchronized wall time. TTFT includes tensor preparation, prefill "
            "and first argmax. Tokenization excluded."
        ),
        "workload": (
            "Fixed held-out token sequences. EOS ignored to execute equal "
            "work. 255 decode steps after the first token."
        ),
        "ttft_repetitions": args.repeats,
        "seed": 2926,
        "checkpoint": args.checkpoint,
    }
    completed = {(r["model"], r["batch"], r["prompt_tokens"]) for r in results["rows"]}

    for selected_model in args.models.split(","):
        group = {"OCC": None, "0": 0, "Full": "Full"}[selected_model]
        name = "Group 0" if selected_model == "0" else selected_model
        stable = {r["prompt_tokens"] for r in results["stability"] if r["model"] == name}

        if (
            all(
                (name, batch, length) in completed
                for length in [512, 4096, 16384, 32768]
                for batch in [1, 8, 32]
            )
            and len(stable) == 2
        ):
            continue

        status(f"Loading {name}")
        engine = Engine(ROOT, group=group, checkpoint=args.checkpoint)

        for length in [512, 4096, 16384, 32768]:
            for batch in [1, 8, 32]:
                if (name, batch, length) in completed:
                    continue

                status(
                    f"{name}: batch {batch}, {length:,} prompt tokens",
                    model=name,
                    batch=batch,
                    prompt_tokens=length,
                )
                prompts = [pool[i * 1000 : i * 1000 + length] for i in range(batch)]
                measured = measure(engine, prompts, tokenizer, 256, args.repeats)
                row = dict(
                    model=name,
                    batch=batch,
                    prompt_tokens=length,
                    prompt_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
                    **measured,
                )
                results["rows"].append(row)
                atomic(path, results)
                log({**row, "kind": f"latency/{name}/{batch}x{length}"})
                print(
                    json.dumps({k: v for k, v in row.items() if not k.endswith("samples_ms")}),
                    flush=True,
                )

        for length in [4096, 32768]:
            if length in stable:
                continue

            status(f"{name}: 2,048-token continuation, {length:,}-token prompt")
            measured = measure(engine, [pool[:length]], tokenizer, 2048, 1)
            results["stability"].append(dict(model=name, batch=1, prompt_tokens=length, **measured))
            atomic(path, results)
            log({**measured, "kind": f"latency/stability/{name}/{length}"})

        del engine
        gc.collect()
        torch.cuda.empty_cache()

    status(f"Completed latency measurements for requested models: {args.models}", complete=True)


if __name__ == "__main__":
    main()
