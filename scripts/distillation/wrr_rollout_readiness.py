"""Measure reachable verified answers before spending GPU time on RL updates."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch

from occ_distill.data.recovery_tasks import build
from occ_distill.runtime import tracking
from occ_distill.runtime.paths import ROOT
from occ_distill.training.grpo import completion_logprobs, pack_rollout_group
from occ_distill.training.verifiable_rewards import (
    final_answer,
    identifier_diagnostics,
    math_reward,
    numeric,
    retrieval_reward,
)


@torch.inference_mode()
def prefill_scores(engine, record, pad_id):
    """Score the same prefixes in chunks using the training objective's logprob projection."""
    embedding = engine.model.embed_tokens.weight
    tokens, behavior, mask, _ = pack_rollout_group(record, pad_id, device=embedding.device)
    prompt_width = len(record["prompt_ids"])
    capacity = math.ceil(tokens.shape[1] / 2048) * 2048
    engine.allocate(tokens.shape[0], capacity)
    engine.state.reset(tokens.new_zeros(tokens.shape[0]))
    spans = []
    for offset in range(0, tokens.shape[1], engine.prefill_tokens):
        hidden = engine.forward(
            tokens[:, offset : offset + engine.prefill_tokens], offset, all_hidden=True
        )
        start = max(prompt_width - 1 - offset, 0)
        if start < hidden.shape[1]:
            spans.append(hidden[:, start:])
    by_token = completion_logprobs(
        torch.cat(spans, dim=1),
        embedding,
        tokens[:, prompt_width - 1 :],
        mask,
        temperature=record["temperature"],
    )
    return (by_token - behavior)[mask].tolist()


def summarize(rows, parity):
    summary = {key: mean(row[key] for row in rows) for key in rows[0]}
    summary["prompts"] = len(rows)
    for name, errors in parity.items():
        absolute = sorted(map(abs, errors))
        summary[f"{name}_logprob_abs_error_mean"] = mean(absolute)
        summary[f"{name}_logprob_abs_error_p95"] = absolute[math.ceil(0.95 * len(absolute)) - 1]
        summary[f"{name}_logprob_abs_error_max"] = absolute[-1]
        summary[f"{name}_initial_clip_fraction"] = mean(
            value < math.log(0.8) or value > math.log(1.2) for value in errors
        )
    return summary


def main():
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine

    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--occ", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained((ROOT / "runs/model-path.txt").read_text().strip())
    engine = Engine(ROOT) if args.occ else Engine(ROOT, group="Full", checkpoint=args.checkpoint)
    generator = torch.Generator(device="cuda").manual_seed(4096)
    records = [
        ("math" if r["kind"] == "math" else "retrieval_short", r)
        for r in build("validation", 12, 64, 4096)
    ] + [
        ("retrieval_long", r)
        for r in build("validation", 12, 512, 4196)
        if r["kind"] == "retrieval"
    ]
    metrics = {domain: [] for domain in ("math", "retrieval_short", "retrieval_long")}
    parity = {}
    with args.output.open("x", encoding="utf-8") as stream:
        for domain, record in records:
            kind = record["kind"]
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": record["prompt"]}],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            max_new = 256 if kind == "math" else 128
            eos_ids = {tokenizer.eos_token_id}
            outputs, logprobs = engine.generate(
                [ids] * 8,
                max_new,
                tokenizer.pad_token_id,
                eos_ids,
                temperature=0.8,
                generator=generator,
                return_logprobs=True,
            )
            rewards, exact, content, format_valid, truncated = [], [], [], [], []
            for sequence in outputs:
                response = tokenizer.decode(sequence, skip_special_tokens=True)
                if kind == "math":
                    score = math_reward(response, record["target"])
                    solved = bool(score)
                    format_valid.append(numeric(final_answer(response)) is not None)
                    content.append(score)
                else:
                    score, solved = retrieval_reward(response, record["target"])
                    format_valid.append(final_answer(response) is not None)
                    content.append(identifier_diagnostics(response, record["target"])["recall"])
                rewards.append(score)
                exact.append(solved)
                truncated.append(len(sequence) == max_new and sequence[-1] not in eos_ids)
            row = dict(
                id=record["id"],
                kind=kind,
                domain=domain,
                prompt_tokens=len(ids),
                prompt_ids=ids,
                completion_ids=outputs,
                rollout_logprobs=logprobs,
                temperature=0.8,
                score=rewards,
                exact=exact,
                content=content,
                format_valid=format_valid,
                truncated=truncated,
            )
            if domain not in parity:
                replay = engine.score_completions(
                    [ids] * 8, outputs, tokenizer.pad_token_id, temperature=row["temperature"]
                )
                parity[domain] = {
                    "eager": [
                        rescored - sampled
                        for samples, rescored in zip(logprobs, replay, strict=True)
                        for sampled, rescored in zip(samples, rescored, strict=True)
                    ],
                    "prefill": prefill_scores(engine, row, tokenizer.pad_token_id),
                }
            metrics[domain].append(
                dict(
                    sampled_accuracy=mean(exact),
                    pass_at_eight=any(exact),
                    mixed_reward_groups=min(rewards) < max(rewards),
                    content_score=mean(content),
                    format_valid=mean(format_valid),
                    truncated=mean(truncated),
                )
            )
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
    for domain, rows in metrics.items():
        record = dict(kind=f"rollout/{domain}", **summarize(rows, parity[domain]))
        print(json.dumps(record, allow_nan=False), flush=True)
        tracking.log(record)


if __name__ == "__main__":
    tracking.start("rollout-readiness")
    try:
        main()
    finally:
        tracking.finish()
