import math

import lm_eval
from lm_eval.tasks import TaskManager
from lm_eval.api.model import LM

import torch

from occ_distill.evaluation.common import LOCK, OUTPUT, progress, save_result
from occ_distill.models.tied_vocab import tied_scores


class HarnessModel(LM):
    def __init__(self, engine, tokenizer, model_name):
        super().__init__()
        self.engine, self.tokenizer, self.model_name = engine, tokenizer, model_name
        self._device = torch.device("cuda")

    @torch.inference_mode()
    def loglikelihood(self, requests):
        encoded = []

        for index, request in enumerate(requests):
            context, continuation = request.args
            spaces = len(context) - len(context.rstrip())

            if spaces:
                continuation = context[-spaces:] + continuation
                context = context[:-spaces]

            ctx = self.tokenizer(context, add_special_tokens=False).input_ids
            all_ids = self.tokenizer(context + continuation, add_special_tokens=False).input_ids

            if not ctx:
                all_ids = [self.tokenizer.eos_token_id] + all_ids
                ctx = [self.tokenizer.eos_token_id]

            encoded.append((index, all_ids, len(ctx)))

        encoded.sort(key=lambda x: len(x[1]))
        results = [None] * len(encoded)

        for start in range(0, len(encoded), 16):
            batch = encoded[start : start + 16]
            width = max(len(row[1]) - 1 for row in batch)
            self.engine.allocate(len(batch), math.ceil(width / 2048) * 2048)
            left = torch.tensor([width - len(row[1]) + 1 for row in batch], device="cuda")
            self.engine.state.reset(left)
            ids = torch.full(
                (len(batch), width + 1),
                self.tokenizer.pad_token_id,
                device="cuda",
                dtype=torch.long,
            )
            starts = []

            for i, (_, tokens, ctx) in enumerate(batch):
                pad = width - len(tokens) + 1
                ids[i, pad:] = torch.tensor(tokens, device="cuda")
                starts.append(pad + ctx - 1)

            scores = torch.zeros(len(batch), device="cuda")
            exact = torch.ones(len(batch), device="cuda", dtype=torch.bool)

            chunk = self.engine.prefill_tokens
            for offset in range(0, width, chunk):
                end = min(offset + chunk, width)
                hidden = self.engine.forward(ids[:, offset:end], offset, all_hidden=True)
                rows, positions = [], []

                for i, first in enumerate(starts):
                    for position in range(max(first, offset), end):
                        rows.append(i)
                        positions.append(position - offset)

                for begin in range(0, len(rows), 64):
                    r = torch.tensor(rows[begin : begin + 64], device="cuda")
                    p = torch.tensor(positions[begin : begin + 64], device="cuda")
                    logits = tied_scores(self.engine.model.embed_tokens, hidden[r, p]).float()
                    target = ids[r, p + offset + 1]
                    values = logits.gather(1, target[:, None])[:, 0] - logits.logsumexp(-1)
                    scores.index_add_(0, r, values)
                    wrong = logits.argmax(-1) != target
                    exact[r[wrong]] = False

            for (index, _, _), score, greedy in zip(
                batch, scores.tolist(), exact.tolist(), strict=False
            ):
                results[index] = (score, greedy)

            progress(
                f"{self.model_name}: scored "
                f"{min(start + 16, len(encoded))}/{len(encoded)} answer choices"
            )

        return results

    def loglikelihood_rolling(self, requests):
        raise ValueError("The pinned tiny suite uses conditional likelihood and generation.")

    def generate_until(self, requests):
        encoded = []

        for i, request in enumerate(requests):
            context, options = request.args
            encoded.append(
                (i, self.tokenizer(context, add_special_tokens=False).input_ids, options)
            )

        encoded.sort(key=lambda x: len(x[1]))
        results = [None] * len(encoded)

        for start in range(0, len(encoded), 8):
            batch = encoded[start : start + 8]
            max_new = max(row[2].get("max_gen_toks", 256) for row in batch)
            outputs = self.engine.generate(
                [r[1] for r in batch],
                max_new,
                self.tokenizer.pad_token_id,
                {self.tokenizer.eos_token_id},
            )

            for (index, _, options), tokens in zip(batch, outputs, strict=False):
                text = self.tokenizer.decode(tokens, skip_special_tokens=True)
                stop = options.get("until", [])

                for marker in [stop] if isinstance(stop, str) else stop:
                    if marker:
                        text = text.split(marker)[0]

                results[index] = text

            progress(
                f"{self.model_name}: generated "
                f"{min(start + 8, len(encoded))}/{len(encoded)} GSM8k answers"
            )

        return results

    @property
    def tokenizer_name(self):
        return "OCC-4B-pinned"

    def apply_chat_template(self, chat_history, add_generation_prompt=True):
        return self.tokenizer.apply_chat_template(
            chat_history,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
            enable_thinking=False,
        )


def _run_tiny(engine, tokenizer, model_name):
    names = [
        "tinyArc",
        "tinyHellaswag",
        "tinyMMLU",
        "tinyTruthfulQA",
        "tinyWinogrande",
        "tinyGSM8k",
    ]
    model = HarnessModel(engine, tokenizer, model_name)
    manager = TaskManager()

    for name in names:
        if (OUTPUT / model_name / f"{name}.json").exists():
            continue

        dataset = "tinyBenchmarks/" + ("tinyAI2_arc" if name == "tinyArc" else name)
        config = manager._factory._load_full_config(manager.task_index[name], None)
        config["dataset_kwargs"] = {"revision": LOCK["datasets"][dataset]["revision"]}
        progress(f"{model_name}: {name}, 100 fixed items")
        result = lm_eval.simple_evaluate(
            model=model,
            tasks=[config],
            bootstrap_iters=0,
            log_samples=True,
            apply_chat_template=False,
            random_seed=2926,
            numpy_random_seed=2926,
            torch_random_seed=2926,
            fewshot_random_seed=1234,
        )
        details = result["samples"][name]
        # Official published templates/order and gp-IRT (IRT++) aggregation remain in the harness.
        metric = (
            "exact_match,strict-match"
            if name == "tinyGSM8k"
            else ("acc,none" if name == "tinyTruthfulQA" else "acc_norm,none")
        )
        raw_metric = metric.split(",")[0]
        chosen = [r for r in details if r.get("filter", "none") == metric.split(",")[1]]

        if not chosen:
            chosen = details

        records = [dict(id=r["doc_id"], score=float(r[raw_metric]), details=r) for r in chosen]
        assert len(records) == 100, (name, len(records))
        raw_score = sum(r["score"] for r in records) / len(records)
        save_result(
            model_name,
            name,
            records,
            score=raw_score,
            irt_plus_plus=result["results"][name][metric],
            official_metrics=result["results"][name],
            config=result.get("configs", {}).get(name),
            prompt_protocol="Published completion template, apply_chat_template=False",
        )


def run_tiny(engine, tokenizer, model_name):
    # The pinned tinyBenchmarks package opens its IRT asset relative to the process cwd.
    import os

    from occ_distill.runtime.paths import ROOT

    asset = ROOT / "tinyBenchmarks.pkl"

    if not asset.is_file():
        raise FileNotFoundError(
            "Run prepare-eval to materialize the pinned tinyBenchmarks IRT asset."
        )

    previous = os.getcwd()

    try:
        os.chdir(ROOT)

        return _run_tiny(engine, tokenizer, model_name)
    finally:
        os.chdir(previous)
