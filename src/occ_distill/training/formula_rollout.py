"""Opt-in plan sampling for the original Loop policy. No data outside policy may be used."""

import json
import statistics

from occ_distill.runtime.events import emit
from occ_distill.data.holdout_guard import digest
from occ_distill.training.formula_credit import credit, question, verifier_bank


def prepare(tasks, plan, cfg):
    spec = cfg.get("formula")
    if not spec:
        return None
    if (
        cfg["branch_tokens"]
        or cfg["marker_arm"]
        or not cfg["verified_final_digits"]
        or not 1 <= spec["tokens"] <= 96
        or not 0.1 <= spec["temperature"] <= 1.5
    ):
        raise ValueError("Incompatible formula rollout plan")
    bank = verifier_bank(tasks)
    keys = [(task["id"], question(task)) for task, p in plan if task["kind"] == "math" and not p]
    if (
        digest(bank) != spec["bank_sha256"]
        or len(keys) != 48
        or len(set(keys)) != 48
        or digest(keys) != spec["prompts_sha256"]
    ):
        raise ValueError("Unpinned auxiliary prompts")
    return bank


def metadata(tokenizer, task, cfg, step, bank):
    source = question(task)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": source}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt = prompt + tokenizer.encode("Expression:", add_special_tokens=False)
    return dict(
        id=task["id"],
        step=step,
        bank=digest(bank[task["family"]]),
        seed=cfg["seed"] + 300000 + step,
        prompt_ids=prompt,
        temperature=cfg["formula"]["temperature"],
    )


def inspect(tokenizer, task, record, cfg, step, bank):
    header = metadata(tokenizer, task, cfg, step, bank)
    if any(record.get(k) != v for k, v in header.items()):
        raise ValueError("Formula question or seed changed")
    cap = cfg["formula"]["tokens"]
    eos = tokenizer.eos_token_id
    sequences = record["completion_ids"]
    if len(sequences) != cfg["train_n"]:
        raise ValueError("Unpaired program batch")
    for seq, cut in zip(sequences, record["truncated"], strict=True):
        if (
            not 0 < len(seq) <= cap
            or eos in seq[:-1]
            or cut != (seq[-1] != eos)
            or (cut and len(seq) != cap)
        ):
            raise ValueError("Incomplete expression rollout")
    group, results = credit(task, record, tokenizer, bank)
    if "checks" in record and record["checks"] != results:
        raise ValueError("Formula solutions changed on replay")
    return group, results


def sample(engine, tokenizer, task, cfg, step, bank, output, *, replay=False):
    import torch

    record = metadata(tokenizer, task, cfg, step, bank)
    inputs = [record["prompt_ids"]] * cfg["train_n"]
    seqs, probs = engine.generate(
        inputs,
        cfg["formula"]["tokens"],
        tokenizer.pad_token_id,
        {tokenizer.eos_token_id},
        temperature=record["temperature"],
        generator=torch.Generator(device="cuda").manual_seed(record["seed"]),
        return_logprobs=True,
    )
    record.update(
        completion_ids=seqs,
        rollout_logprobs=probs,
        truncated=[row[-1] != tokenizer.eos_token_id for row in seqs],
    )
    if replay:
        direct = engine.score_completions(
            inputs, seqs, tokenizer.pad_token_id, temperature=record["temperature"]
        )
        diff = [
            abs(x - y)
            for row, ref in zip(direct, probs, strict=True)
            for x, y in zip(row, ref, strict=True)
        ]
        emit("rl_formula_replay", step=step, max_error=max(diff), mean_error=statistics.mean(diff))
        if statistics.mean(diff) > cfg["max_eager_error"]:
            raise ValueError("Formula sampling differs from eager replay")
    chosen, checks = inspect(tokenizer, task, record, cfg, step, bank)
    record["checks"] = checks
    with output.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, allow_nan=False) + "\n")
    eligible = [r for r in checks if r]
    emit(
        "rl_formula",
        step=step,
        eligible=chosen is not None,
        parsed=len(eligible),
        solved=sum(v["all"] for v in eligible),
        lucky=sum(v["hit"] and not v["all"] for v in eligible),
        tokens=sum(map(len, seqs)),
        active=sum(map(sum, chosen["credit_mask"])) if chosen else 0,
    )
    return chosen


def replay_file(tokenizer, sources, plan, cfg, path):
    bank = prepare(sources, plan, cfg)
    if not bank:
        if path.exists():
            raise ValueError("Unplanned program file")
        return {}
    with path.open(encoding="utf-8") as stream:
        samples = [json.loads(line) for line in stream]
    requested = [(step, t) for step, (t, _) in enumerate(plan, 1) if t["kind"] == "math"]
    counts = {}
    for (step, task), r in zip(requested, samples, strict=True):
        if "checks" not in r:
            raise ValueError("Missing verification results")
        group, _ = inspect(tokenizer, task, r, cfg, step, bank)
        if group:
            counts[step] = (len(group["indices"]), sum(map(sum, group["credit_mask"])))
    return counts
