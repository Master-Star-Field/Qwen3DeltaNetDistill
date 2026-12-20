"""Check GPU likelihood scoring and native tool formatting before benchmark execution."""

import gc
import json
from types import SimpleNamespace

from occ_distill.runtime.events import ROOT
from occ_distill.evaluation.bfcl import parse_tools
from occ_distill.evaluation.tiny import HarnessModel
from occ_distill.evaluation.engine import Engine
from occ_distill.evaluation.latency import atomic

import torch

from transformers import AutoTokenizer


def test_eval_integration():
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained((ROOT / "runs/model-path.txt").read_text().strip())
    results = {}
    for group in [None, 0]:
        engine = Engine(
            ROOT, group=group, checkpoint=ROOT / "checkpoints/prediction-group-7-complete"
        )
        model = HarnessModel(engine, tokenizer, "integration-check")
        requests = [
            SimpleNamespace(args=("The capital of France is", " Paris.")),
            SimpleNamespace(args=("Two plus two equals", " four.")),
        ]
        batched = model.loglikelihood(requests)
        independent = [model.loglikelihood([request])[0] for request in requests]
        difference = max(abs(a[0] - b[0]) for a, b in zip(batched, independent, strict=False))
        assert difference < 0.2, difference
        schema = {
            "name": "add",
            "description": "Add two integers.",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        }
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": "Use the add tool to add 12 and 37."}],
            tools=[{"type": "function", "function": schema}],
            tokenize=False,
            enable_thinking=False,
            add_generation_prompt=True,
        )
        ids = tokenizer(prompt, add_special_tokens=False).input_ids
        outputs = engine.generate([ids], 128, tokenizer.pad_token_id, {tokenizer.eos_token_id})
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        calls = parse_tools(text, {"add": schema})
        assert calls == [{"name": "add", "arguments": {"a": 12, "b": 37}}], (group, text, calls)
        results[str(group)] = {
            "batched_likelihood_max_difference": difference,
            "tool_response": text,
            "recurrent_bytes": engine.state.memory(len(ids))["recurrent_bytes"],
        }
        del model, engine
        gc.collect()
        torch.cuda.empty_cache()
    atomic(ROOT / "runs/evaluation/integration-checks.json", results)
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    test_eval_integration()
