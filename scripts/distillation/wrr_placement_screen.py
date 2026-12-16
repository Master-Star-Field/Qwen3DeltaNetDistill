"""Compare four-group placements on independent development prompts."""

import argparse
import gc
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from occ_distill.data.recovery_tasks import build
from occ_distill.evaluation.engine import Engine
from occ_distill.models.full_width import FullWidthDecoder
from occ_distill.runtime import tracking
from occ_distill.runtime.paths import ROOT
from occ_distill.training.verifiable_rewards import (
    final_answer,
    identifier_diagnostics,
    math_reward,
    retrieval_reward,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-reads", type=int, default=2, choices=(1, 2))
    parser.add_argument("--halt-rms", type=float)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained((ROOT / "runs/model-path.txt").read_text().strip())
    inputs = []
    for record in build("validation", 24, 512, 2926):
        prompt = record["prompt"]
        if record["kind"] == "retrieval":
            prompt += "\nOutput only the requested IDs with the required prefix."
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs.append((record, encoded))
    eos = {tokenizer.eos_token_id}
    for groups in (None, [3, 4, 6, 7], [2, 4, 6, 7]):
        engine = Engine(
            ROOT,
            group="Full" if groups else None,
            checkpoint=args.checkpoint,
            active_groups=groups,
        )
        if groups:
            for block in engine.model.layers:
                if isinstance(block, FullWidthDecoder):
                    block.set_wrr_depth(args.extra_reads, halt_rms=args.halt_rms)
        rows = []
        for kind in ("math", "retrieval"):
            subset = [item for item in inputs if item[0]["kind"] == kind]
            for start in range(0, len(subset), 4):
                batch = subset[start : start + 4]
                outputs = engine.generate(
                    [ids for _, ids in batch],
                    384 if kind == "math" else 256,
                    tokenizer.pad_token_id,
                    eos,
                    graph=args.halt_rms is None,
                )
                for (record, ids), output in zip(batch, outputs, strict=True):
                    diagnostics = {}
                    response = tokenizer.decode(output, skip_special_tokens=True)
                    if kind == "math":
                        score = math_reward(response, record["target"])
                        exact = bool(score)
                    else:
                        score, exact = retrieval_reward(response, record["target"])
                        diagnostics = identifier_diagnostics(response, record["target"])
                    rows.append(
                        dict(
                            id=record["id"],
                            kind=kind,
                            tokens=len(ids),
                            score=score,
                            exact=exact,
                            has_final_answer=final_answer(response) is not None,
                            ended_before_limit=output[-1] in eos,
                            response=response,
                            diagnostic=diagnostics,
                        )
                    )
        with args.output.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    dict(
                        groups=groups,
                        extra_reads=args.extra_reads,
                        halt_rms=args.halt_rms,
                        records=rows,
                    )
                )
                + "\n"
            )
        del engine
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    tracking.start("placement-screen")
    try:
        main()
    finally:
        tracking.finish()
