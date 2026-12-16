"""Compare complete WRR inference runs and surface process-order effects."""

import argparse
import json
from pathlib import Path

PROFILES = {(batch, length) for batch in (1, 8) for length in (512, 4096, 16384, 32768)}


def rows_for(result, model):
    rows = [r for r in result["rows"] if r["model"] == model]
    keyed = {(r["batch"], r["prompt_tokens"]): r for r in rows}
    if set(keyed) != PROFILES or len(rows) != len(PROFILES):
        raise ValueError(f"Incomplete or duplicated inference profiles for {model}")
    if not all(r["finite_final_logits"] for r in rows):
        raise ValueError(f"{model} produced nonfinite logits")
    return keyed


def evaluate(root):
    results = {}
    for mode in ("shared-process", "isolated-process"):
        path = root / mode / "runs/evaluation/latency.json"
        results[mode] = json.loads(path.read_text(encoding="utf-8"))
    shared, isolated = results.values()
    if shared["protocol"] != isolated["protocol"]:
        raise ValueError("The inference protocols differ between process modes")
    modes = [
        rows_for(shared, "OCC"),
        rows_for(shared, "Full"),
        rows_for(isolated, "Full"),
    ]
    report = []
    for key in sorted(PROFILES):
        samples = [mode[key] for mode in modes]
        identities = {(r["prompt_sha256"], r["generated_tokens_per_request"]) for r in samples}
        if len(identities) != 1:
            raise ValueError(f"Mismatched prompts or generation length: {key}")
        row = dict(batch=key[0], context=key[1])
        for name, result in zip(("occ", "wrr_shared", "wrr_isolated"), samples, strict=True):
            row[name] = {
                "peak_gib": max(
                    result["peak_allocated_bytes"],
                    result["warmup_prefill_peak_bytes"],
                    result["capture_peak_bytes"],
                )
                / 2**30,
                "timed_peak_gib": result["peak_allocated_bytes"] / 2**30,
                "prefill_gib": result["warmup_prefill_peak_bytes"] / 2**30,
                "capture_gib": result["capture_peak_bytes"] / 2**30,
                "ttft_ms": result["ttft_p50_ms"],
                "decode_tokens_per_sec": result["decode_tokens_per_second"],
            }
        report.append(row)
    return dict(rows=report, model_memory={m: r["model_memory"] for m, r in results.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(evaluate(parser.parse_args().root), indent=2))
