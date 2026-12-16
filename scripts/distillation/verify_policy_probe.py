"""Independently replay labels and check the paired post-RL comparison."""

import argparse
import json
import math
from pathlib import Path

from occ_distill.runtime.io import sha256
from occ_distill.training.grounded_math import fallback_record
from occ_distill.training.identifier_credit import identifier_credit
from occ_distill.training.policy_probe import (
    load_tasks,
    make_plan,
    read,
    render,
    score_text,
    summarize,
)
from occ_distill.training.trace_credit import mode_for
from occ_distill.training.trace_verify import check_trace
from occ_distill.training.verified_actions import branch_digits, branch_question, final_digits


def rows(file):
    with file.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f]


def verify(root):
    from transformers import AutoTokenizer

    folder = root / "runs"
    params = read(folder / "rl-profile.json")
    cfg = params["config"]
    if read(folder / "rl-config.json") != cfg:
        raise ValueError("Unplanned change to the policy profile")
    report = read(folder / "rl-result.json")
    manifest = read(folder / "guarded-corpus.json")
    if sha256(folder / "guarded-corpus.json") != cfg["manifest_sha256"]:
        raise ValueError("Unexpected corpus manifest")
    source = load_tasks(root / "data", manifest)
    tasks = {t["id"]: t for split in source.values() for t in split}
    expected = [s[0] for s in params["plan"]]
    dev = params["dev"]
    if params["plan"] != [
        [task["id"], marker] for task, marker in make_plan(source["policy"], cfg)
    ]:
        raise ValueError("The training prompt allocation changed")
    if set(dev) != {t["id"] for t in source["policy_dev"]}:
        raise ValueError("The policy evaluation changed")
    if (
        len(expected) != len(set(expected))
        or set(dev).intersection(expected)
        or len(dev) != len(set(dev))
    ):
        raise ValueError("Invalid train/dev split")
    if len(expected) != cfg["steps"] or len(dev) != len(source["policy_dev"]):
        raise ValueError("Incomplete plan")
    groups = ["train", "before", "after"]
    if cfg["occ_control"]:
        groups.append("occ")
    if (folder / "warm-config.json").is_file():
        from occ_distill.training.policy_warmup import verify_warm

        report["cold"] = verify_warm(root, cfg, source, manifest)
        groups.append("cold")
    cache = None
    process_samples = {}
    identifier_tokens = {}
    mixed_groups = {}
    numeric_actions = {}
    trace_mode = mode_for(cfg)
    expected_traces = {}
    branches_file = folder / "rollouts-branch.jsonl"
    branches = rows(branches_file) if branches_file.is_file() else []
    branch_lookup = {b["step"]: b for b in branches}
    if len(branches) != len(branch_lookup):
        raise ValueError("Duplicated branch")
    model = Path((folder / "model-path.txt").read_text().strip())
    if sha256(model / "tokenizer.json") != manifest["tokenizer_sha256"]:
        raise ValueError("The policy tokenizer changed")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    from occ_distill.training.formula_rollout import replay_file

    programs = replay_file(
        tokenizer,
        source["policy"],
        make_plan(source["policy"], cfg),
        cfg,
        folder / "rollouts-formula.jsonl",
    )
    for group in groups:
        data = rows(folder / f"rollouts-{group}.jsonl")
        train = group == "train"
        if [r["id"] for r in data] != (expected if train else dev):
            raise ValueError("Unexpected trajectory IDs")
        if not train:
            identity = [
                (r["id"], r["seed"], r["prompt_ids"], r["temperature"], r["max_new"]) for r in data
            ]
            if cache is not None and cache != identity:
                raise ValueError("Evaluation changed between policies")
            cache = identity
        for i, r in enumerate(data):
            task = tasks[r["id"]]
            if task["kind"] != r["kind"] or task["family"] != r["family"]:
                raise ValueError("Wrong task or generator family")
            if task["split"] != ("policy" if train else "policy_dev"):
                raise ValueError("Invalid trajectory split")
            if r["prefix"] != (params["plan"][i][1] if train else ""):
                raise ValueError("Unplanned conditioning")
            seed = cfg["seed"] + (i + 1 if train else 100000 + i)
            cap = cfg["math_tokens" if task["kind"] == "math" else "ledger_tokens"]
            if r["prefix"]:
                cap = min(cap, 96)
            if (
                r["prompt_ids"] != render(tokenizer, task, r["prefix"])
                or r["seed"] != seed
                or r["temperature"] != cfg["temperature"]
                or r["max_new"] != cap
            ):
                raise ValueError("Unexpected prompt, sampler seed or generation settings")
            if len(r["responses"]) != cfg["train_n" if train else "dev_n"]:
                raise ValueError("Sample count mismatch")
            for text, score, exact, valid, actions, logp in zip(
                r["responses"],
                r["score"],
                r["exact"],
                r["format_valid"],
                r["completion_ids"],
                r["rollout_logprobs"],
                strict=True,
            ):
                if score_text(task, text) != (score, exact, valid):
                    raise ValueError("The reported reward does not match the output")
                if r["prefix"] + tokenizer.decode(actions, skip_special_tokens=True) != text:
                    raise ValueError("Action IDs differ from the scored response")
                if (
                    not actions
                    or len(actions) != len(logp)
                    or not all(math.isfinite(x) and x <= 0.00001 for x in logp)
                ):
                    raise ValueError("Invalid sampled action probabilities")
            if train and cfg.get("gated_process", False):
                proposal = fallback_record(task, r, tokenizer)
                if proposal:
                    process_samples[i + 1] = len(proposal["indices"])
            if train:
                mixed_groups[i + 1] = max(r["score"]) > min(r["score"])
                if cfg.get("verified_final_digits") and task["kind"] == "math":
                    outcome, conflicts = final_digits(
                        task, r, tokenizer, guard=cfg.get("calculation_guard", "lines")
                    )
                    step_idx = i + 1
                    expect = (
                        cfg.get("branch_tokens", 0)
                        and not r["prefix"]
                        and outcome is None
                        and step_idx not in process_samples
                        and sum(r["exact"]) == conflicts
                        and branch_question(task) is not None
                    )
                    branch = branch_lookup.pop(step_idx, None)
                    if bool(expect) != (branch is not None):
                        raise ValueError("Unexpected branch selection")
                    comparison = None
                    if branch is not None:
                        prompts = render(tokenizer, task) + tokenizer.encode(
                            branch["hint"], add_special_tokens=False
                        )
                        length = cfg["branch_tokens"]
                        if (
                            branch["seed"] != cfg["seed"] + 200000 + step_idx
                            or len(branch["responses"]) != cfg["train_n"]
                            or branch["prompt_ids"] != prompts
                            or branch["temperature"] != cfg["temperature"]
                            or any(not s or len(s) > length for s in branch["completion_ids"])
                            or any(
                                not math.isfinite(x) or x > 1.0e-5
                                for seq in branch["rollout_logprobs"]
                                for x in seq
                            )
                            or branch["truncated"]
                            != [
                                len(s) == length and s[-1] != tokenizer.eos_token_id
                                for s in branch["completion_ids"]
                            ]
                        ):
                            raise ValueError("Unverified branched actions")
                        comparison = branch_digits(task, branch, tokenizer)
                    actions = outcome or comparison
                    if outcome and trace_mode:
                        expected_traces[step_idx] = outcome
                    tokens = (
                        sum(
                            len(q) - (0 if trace_mode else k)
                            for q, k in zip(
                                actions["completion_ids"], actions["credit_start"], strict=True
                            )
                        )
                        if actions
                        else 0
                    )
                    numeric_actions[step_idx] = (
                        outcome is not None,
                        conflicts,
                        branch is not None,
                        len(comparison["indices"]) if comparison else 0,
                        tokens,
                    )
                if cfg.get("identifier_credit") and task["kind"] != "math" and mixed_groups[i + 1]:
                    mask = identifier_credit(r, task["target"], tokenizer, ordered=task["ordered"])
                    identifier_tokens[i + 1] = sum(map(sum, mask)) if mask else 0
        summary = summarize(data)
        if read(folder / f"summary-{group}.json") != summary or (
            not train and report[group] != summary
        ):
            raise ValueError("Reward summary mismatch")
    if branch_lookup:
        raise ValueError("Unexpected additional branches")
    steps = [e for e in rows(folder / "current/events.jsonl") if e["kind"] == "rl_train"]
    if [r["step"] for r in steps] != list(range(1, cfg["steps"] + 1)):
        raise ValueError("Missing pilot steps")
    trace_path = folder / "trace-credit.jsonl"
    traces = rows(trace_path) if trace_path.exists() else []
    if [r["step"] for r in traces] != list(expected_traces) or trace_mode and not traces:
        raise ValueError("Missing or repeated free-response credit")
    for r in traces:
        check_trace(steps[r["step"] - 1], r, expected_traces[r["step"]], cfg)
        if trace_mode == "contrast":
            from occ_distill.training.plan_contrast import fingerprint, prompts

            if r["plan_sha256"] != fingerprint(prompts(tasks[r["id"]], tokenizer)):
                raise ValueError("The training-side pair has changed")
    if [r["step"] for r in steps if "trace_samples" in r] != list(expected_traces):
        raise ValueError("Unexpected trace update")
    updates = 0
    for step in steps:
        expected_process = process_samples.get(step["step"], 0)
        expected_tokens = identifier_tokens.get(step["step"])
        outcome, conflicts, attempt, samples, numeric_tokens = numeric_actions.get(
            step["step"], (False, 0, False, 0, 0)
        )
        count, formula_tokens = programs.get(step["step"], (0, 0))
        if (
            bool(step.get("formula_group")) != bool(count)
            or step.get("formula_samples", 0) != count
            or (count and step.get("response_tokens") != formula_tokens)
        ):
            raise ValueError("Unverified expression credit")
        if count:
            expected_process = 0
            outcome = False
            numeric_tokens = formula_tokens
        if (
            bool(step.get("final_digit_group")) != outcome
            or step.get("contradictory_successes", 0) != conflicts
            or bool(step.get("branch_attempt")) != attempt
            or bool(step.get("branch_group")) != bool(samples)
            or step.get("branch_samples", 0) != samples
            or (numeric_tokens and step.get("response_tokens") != numeric_tokens)
            or (
                step["step"] in numeric_actions
                and not numeric_tokens
                and not expected_process
                and step["applied"]
            )
        ):
            raise ValueError("Unverified numeric action credit")
        if (
            bool(step["mixed"]) != mixed_groups[step["step"]]
            or bool(step.get("identifier_group")) != bool(expected_tokens)
            or bool(step.get("identifier_abstain")) != (expected_tokens == 0)
            or (expected_tokens and step.get("response_tokens") != expected_tokens)
            or (expected_tokens == 0 and step["applied"])
        ):
            raise ValueError("Disagreement on identifier credit")
        if (
            bool(step.get("process_group")) != bool(expected_process)
            or step.get("process_samples", 0) != expected_process
        ):
            raise ValueError("Unverified intermediate credit")
        if step["applied"]:
            if (
                not (step["mixed"] or expected_process or samples or count)
                or step["clip_fraction"] > cfg["max_clip_fraction"]
                or not step["gradient_norm"] > 0
            ):
                raise ValueError("Unjustified policy update")
            updates += 1
        if step["updates"] != updates:
            raise ValueError("Corrupt optimizer count")
    result = report["checkpoint"]
    if not updates or updates != result["updates"] or not sum(result["changed_bfloat16"].values()):
        raise ValueError("No verifiable weight updates")
    if sha256(root / "checkpoints/grpo/training.pt") != result["training_sha256"]:
        raise ValueError("Final checkpoint does not match the evaluated artifact")
    if (
        cfg["checkpoint_sha256"] != result["parent_sha256"]
        or cfg["checkpoint_sha256"] == result["training_sha256"]
    ):
        raise ValueError("Unexpected parent or unchanged output")
    print(f"Verified {updates} updates, {len(dev)} paired held-out prompts per model")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    verify(p.parse_args().root)
