"""Held-out paired diagnosis and actual on-policy GRPO updates to an OCC hybrid.

The sampler keeps a static bfloat16 replica for CUDA graphs. Gradient scoring uses
the training kernels, and compares to a frozen copy scored by the same kernels.
A step denotes a fresh prompt group, not necessarily an optimizer update.
"""

import gc
import json
import math
import random
import shutil
import argparse
import statistics
from pathlib import Path
from collections import Counter, defaultdict

import torch

from occ_distill.runtime import tracking
from occ_distill.training import trace_credit, plan_contrast
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.paths import ROOT
from occ_distill.training.grpo import (
    pack_rollout_group,
    clipped_policy_loss,
)
from occ_distill.runtime.events import emit
from occ_distill.data.holdout_guard import digest, verify_inputs
from occ_distill.data.verify_curriculum import solve
from occ_distill.training.grounded_math import fallback_record
from occ_distill.training.verified_actions import final_digits, branch_digits, branch_question
from occ_distill.training.identifier_credit import identifier_credit
from occ_distill.training.verifiable_rewards import (
    numeric,
    math_reward,
    final_answer,
    retrieval_reward,
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_tasks(folder, manifest):
    result, seen = {}, set()
    for split in ("policy", "policy_dev"):
        file = folder / (split + ".jsonl")
        expected = manifest["splits"][split]
        if sha256(file) != expected["sha256"]:
            raise ValueError(f"{split} changed after exclusion checks")
        with file.open(encoding="utf-8") as stream:
            tasks = [json.loads(line) for line in stream]
        if len(tasks) != expected["records"] or len(tasks) != expected["verified"]:
            raise ValueError("Incomplete policy split")
        for task in tasks:
            key = digest(task["prompt"])
            if task["id"] != key or key in seen or task["split"] != split:
                raise ValueError("Duplicate or misassigned policy prompt")
            seen.add(key)
            if task["kind"] not in (
                "math",
                "key_lookup",
                "follow_links",
                "ordered_ids",
                "count_tags",
            ):
                raise ValueError("Unrecognized policy domain")
            if task["ordered"] != (task["kind"] in ("ordered_ids", "count_tags")):
                raise ValueError("Ordering flag disagrees with task")
            if solve(task["kind"], task["family"], task["prompt"]) != task["target"]:
                raise ValueError("Verifier disagrees with supplied target")
        result[split] = tasks
    with (folder / "train.jsonl").open(encoding="utf-8") as file:
        if seen.intersection(json.loads(s)["record_id"] for s in file):
            raise ValueError("Policy prompt reused by supervised curriculum")
    return result


def make_plan(tasks, cfg):
    """Stratify before seeing any rewards. Only helper markers may enter assistant prefixes."""
    families = defaultdict(list)
    for task in tasks:
        if task["split"] != "policy":
            raise ValueError("Development prompt in training plan")
        families[task["family"]].append(task)
    rng = random.Random(cfg["seed"])
    plan = []
    per = cfg["per_family"]
    for key in sorted(families):
        choices = rng.sample(families[key], per)
        for i, task in enumerate(choices):
            plan.append((task, "####" if i == per - 1 and cfg["marker_arm"] else ""))
    rng.shuffle(plan)
    if len(plan) != cfg["steps"] or len({t["id"] for t, _ in plan}) != len(plan):
        raise ValueError("Unexpected policy prompt count")
    return plan


def render(tokenizer, task, prefix=""):
    if prefix not in ("", "####"):
        raise ValueError("Only a constant answer marker is allowed")
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": task["prompt"]}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if prefix:
        ids = ids + tokenizer.encode(prefix, add_special_tokens=False)
    return ids


def score_text(task, response):
    if task["kind"] == "math":
        reward = math_reward(response, task["target"])
        return reward, bool(reward), numeric(final_answer(response)) is not None
    reward, exact = retrieval_reward(response, task["target"], ordered=task["ordered"])
    return reward, exact, final_answer(response) is not None


def sample(engine, tokenizer, task, prefix, cfg, n, seed):
    ids = render(tokenizer, task, prefix)
    max_new = cfg["math_tokens" if task["kind"] == "math" else "ledger_tokens"]
    if prefix:
        max_new = min(max_new, 96)
    eos = {tokenizer.eos_token_id}
    sequences, scores = engine.generate(
        [ids] * n,
        max_new,
        tokenizer.pad_token_id,
        eos,
        temperature=cfg["temperature"],
        generator=torch.Generator(device="cuda").manual_seed(seed),
        return_logprobs=True,
    )

    def decode(seq):
        return prefix + tokenizer.decode(seq, skip_special_tokens=True)

    texts = [decode(s) for s in sequences]
    rewards, exact, valid = zip(*(score_text(task, t) for t in texts), strict=True)
    cuts = {}
    for cap in (128, 256, 512, 768):
        if cap <= max_new:
            cuts[str(cap)] = {
                "early_exact": [score_text(task, decode(s[:cap]))[1] for s in sequences],
                "unfinished": [len(s) >= cap and s[cap - 1] not in eos for s in sequences],
            }
    return dict(
        id=task["id"],
        kind=task["kind"],
        family=task["family"],
        seed=seed,
        prefix=prefix,
        prompt_ids=ids,
        completion_ids=sequences,
        temperature=cfg["temperature"],
        rollout_logprobs=scores,
        score=list(rewards),
        exact=list(exact),
        format_valid=list(valid),
        truncated=[len(s) == max_new and s[-1] not in eos for s in sequences],
        max_new=max_new,
        cuts=cuts,
        responses=texts,
    )


def sample_branch(engine, tokenizer, task, cfg, step):
    """Request a fresh on-policy continuation. Neither prefix nor answer is an action."""
    spec = branch_question(task)
    if spec is None:
        return None
    operation, hint = spec
    prompt = render(tokenizer, task) + tokenizer.encode(hint, add_special_tokens=False)
    seed = cfg["seed"] + 200000 + step
    length = cfg["branch_tokens"]
    sequences, scores = engine.generate(
        [prompt] * cfg["train_n"],
        length,
        tokenizer.pad_token_id,
        {tokenizer.eos_token_id},
        temperature=cfg["temperature"],
        generator=torch.Generator(device="cuda").manual_seed(seed),
        return_logprobs=True,
    )
    return dict(
        id=task["id"],
        step=step,
        operation=list(operation),
        hint=hint,
        prompt_ids=prompt,
        seed=seed,
        temperature=cfg["temperature"],
        completion_ids=sequences,
        rollout_logprobs=scores,
        responses=[tokenizer.decode(s, skip_special_tokens=True) for s in sequences],
        truncated=[len(s) == length and s[-1] != tokenizer.eos_token_id for s in sequences],
    )


def metrics(record):
    mean = statistics.mean
    scores = record["score"]
    return {
        "sampled_accuracy": mean(record["exact"]),
        "reward": mean(scores),
        "pass_at_k": int(any(record["exact"])),
        "mixed": int(min(scores) < max(scores)),
        "format_valid": mean(record["format_valid"]),
        "truncated": mean(record["truncated"]),
        "mean_length": mean(map(len, record["completion_ids"])),
    }


def summarize(records):
    by_domain = defaultdict(list)
    for r in records:
        by_domain[r["kind"]].append(metrics(r))
        by_domain["all"].append(metrics(r))
        if r["kind"] != "math":
            by_domain["ledger"].append(metrics(r))
    return {
        key: {
            "prompts": len(entries),
            **{field: statistics.mean(item[field] for item in entries) for field in entries[0]},
        }
        for key, entries in by_domain.items()
    }


def prob_shift(current, behavior, clip):
    delta = current.float().detach() - behavior.float()
    if not torch.isfinite(delta).all():
        raise ValueError("Nonfinite action likelihood")
    clipped = (delta < math.log1p(-clip)) | (delta > math.log1p(clip))
    return delta, clipped


def score_response(model, prompt, completion, temperature, chunk, leading=None):
    """Detach distant context only. Include the last prompt token in the gradient graph."""
    from occ_distill.models.blocks import State, block_forward, masks_and_rope

    state = State()

    def forward(ids, offset):
        ids = ids[None]
        lengths = ids.new_full((1,), ids.shape[1] + offset)
        hidden, valid, mask, rope = masks_and_rope(model, ids, lengths, offset)
        for block in model.layers:
            hidden = block_forward(block, hidden, state, valid, mask, rope)
        return hidden

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for offset in range(0, prompt.numel() - 1, chunk):
            forward(prompt[offset : min(prompt.numel() - 1, offset + chunk)], offset)
    state.detach()
    inputs = torch.cat((prompt[-1:], completion[:-1]))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features = model.norm(forward(inputs, prompt.numel() - 1))[0]
    pieces = []
    for h, y in zip(features.split(32), completion.split(32), strict=True):
        logits = torch.nn.functional.linear(
            h.to(model.embed_tokens.weight.dtype), model.embed_tokens.weight
        ).float()
        scaled = logits / temperature
        if leading is not None:
            leading.append(trace_credit.leading_pair(scaled))
        pieces.append(-torch.nn.functional.cross_entropy(scaled, y, reduction="none"))
    return torch.cat(pieces)


def backprop_group(policy, reference, record, pad_id, cfg, *, scorer=score_response, paths=None):
    """Normalize over live response tokens, or just a verified numeric span."""
    device = next(policy.parameters()).device
    tokens, behavior, mask, adv = pack_rollout_group(record, pad_id, device=device)
    width = len(record["prompt_ids"])
    mode = record.get("trace_credit")
    if (mode == "contrast") != ("plan_contexts" in record):
        raise ValueError("Missing or unexpected train-only arithmetic contexts")
    if mode and (
        mode != trace_credit.mode_for(cfg)
        or paths is None
        or paths
        or "credit_mask" in record
        or "credit_start" in record
    ):
        raise ValueError("Unverified free-response credit or missing evidence buffer")
    starts = record.get("credit_start", [0] * len(record["completion_ids"]))
    for i, (start, ids) in enumerate(zip(starts, record["completion_ids"], strict=True)):
        if type(start) is not int or not 0 <= start < len(ids):
            raise ValueError("Invalid credit span")
        mask[i, :start] = False
    if "credit_mask" in record:
        if "credit_start" in record:
            raise ValueError("Choose only one type of partial supervision")
        for i, (row, ids) in enumerate(
            zip(record["credit_mask"], record["completion_ids"], strict=True)
        ):
            if len(row) != len(ids) or not all(type(item) is bool for item in row):
                raise ValueError("Invalid sampled action mask")
            mask[i, : len(ids)] = torch.tensor(row, dtype=torch.bool, device=device)
    total = int(mask.sum())
    if not total:
        raise ValueError("Empty action mask")
    deltas, clipped, reverse_kl = [], [], []
    value = 0.0
    for i, ids in enumerate(record["completion_ids"]):
        n = len(ids)
        if "credit_mask" in record and not any(record["credit_mask"][i]):
            continue
        prompt, continuation = tokens[i, :width], tokens[i, width : width + n]
        kwargs = dict(temperature=record["temperature"], chunk=cfg["context_chunk"])
        with torch.no_grad():
            baseline = scorer(reference, prompt, continuation, **kwargs)
            if mode == "contrast":
                contrast = plan_contrast.score_pair(
                    scorer, reference, record["plan_contexts"], continuation, kwargs
                )
        if mode:
            leading = []
            kwargs["leading"] = leading
        current = scorer(policy, prompt, continuation, **kwargs)
        if current.shape != (n,) or baseline.shape != (n,):
            raise ValueError("Action log probabilities have the wrong shape")
        keep = mask[i, :n]
        current, baseline = current[keep], baseline[keep]
        old = behavior[i, :n][keep]
        delta, clip_mask = prob_shift(current, old, cfg["clip"])
        deltas.append(delta.abs())
        clipped.append(clip_mask)
        with torch.no_grad():
            z = baseline - current
            reverse_kl.append(torch.expm1(z) - z)
        if mode:
            pair = torch.cat(leading)
            if pair.shape != (n, 2):
                raise ValueError("Incomplete top-two evidence")
            weight = (
                plan_contrast.weights(contrast, adv[i])
                if mode == "contrast"
                else trace_credit.multipliers(pair, adv[i], mode)
            )
            paths.append(
                dict(
                    index=record["indices"][i],
                    start=record["digit_starts"][i],
                    pair=pair.tolist(),
                    **({"contrast": contrast.tolist()} if mode == "contrast" else {}),
                    weights=weight.tolist(),
                    current=current.detach().tolist(),
                    reference=baseline.tolist(),
                    advantage=float(adv[i]),
                )
            )
            # One column per score so the scalar token advantages broadcast along
            # the singleton dimension only. The KL remains unweighted.
            loss_args = (current[:, None], old[:, None], baseline[:, None], adv[i] * weight)
        else:
            loss_args = (current[None], old[None], baseline[None], adv[i : i + 1])
        loss = clipped_policy_loss(
            *loss_args,
            torch.ones_like(loss_args[0], dtype=torch.bool),
            clip=cfg["clip"],
            kl_weight=cfg["kl_weight"],
        ) * (current.numel() / total)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite policy loss")
        value += float(loss.detach())
        loss.backward()
    return dict(
        **(trace_credit.summarize(paths) if mode else {}),
        **(plan_contrast.metrics(paths) if mode == "contrast" else {}),
        loss=value,
        logprob_abs_error=float(torch.cat(deltas).mean()),
        clip_fraction=float(torch.cat(clipped).float().mean()),
        kl=float(torch.cat(reverse_kl).mean()),
        response_tokens=total,
    )


def check_parent(checkpoint, cfg):
    """Keep the supplied model identity, group selection and shared-depth plan fixed."""
    from occ_distill.models.loop_delta import ARCHITECTURE

    choice = read(checkpoint / "channel-selection.json")
    meta = read(checkpoint / "manifest.json")
    variant = cfg.get("variant", "wrr")
    groups = choice.get("active_groups")
    update = cfg["update_groups"]
    if (
        variant not in ("wrr", "loop_delta")
        or choice.get("variant") != variant
        or groups != cfg["active_groups"]
        or not update
        or update != sorted(set(update))
        or not set(update).issubset(groups)
        or not (checkpoint / "READY").is_file()
        or sha256(checkpoint / "training.pt") != cfg["checkpoint_sha256"]
        or meta.get("training_sha256") != cfg["checkpoint_sha256"]
        or sha256(checkpoint / "channel-selection.json") != cfg["selection_sha256"]
        or meta.get("step") != cfg["parent_step"]
    ):
        raise ValueError("Unverified trained parent or unexpected architecture")
    if variant == "loop_delta" and (
        choice.get("architecture") != ARCHITECTURE
        or any(choice["schedules"].get(str(g)) != [0, 1, 2] for g in groups)
    ):
        raise ValueError("Loop policy requires all three shared-depth passes")


def choose_params(model, cfg):
    if cfg.get("variant") == "loop_delta":
        from occ_distill.models.loop_delta import LoopDeltaDecoder

        chosen = {}
        found = []
        for block in model.layers:
            if not isinstance(block, LoopDeltaDecoder):
                continue
            group, slot = divmod(block.layer_idx, 4)
            if slot or tuple(block.schedule) != (0, 1, 2):
                raise ValueError("Unexpected Loop placement or depth")
            found.append(group)
            if group not in cfg["update_groups"]:
                continue
            for name in ("out_proj", "down_proj"):
                projection = block.projections[name]
                chosen[f"{group}.0.projections.{name}.weight"] = projection.weight
        if (
            found != cfg["active_groups"]
            or not chosen
            or len(chosen) != 2 * len(cfg["update_groups"])
            or len(set(chosen.values())) != len(chosen)
        ):
            raise ValueError("Wrong number of shared projection weights")
        return chosen
    if cfg.get("variant", "wrr") != "wrr":
        raise ValueError("Unsupported policy variant")
    from occ_distill.models.full_width import FullWidthDecoder

    chosen = {}
    for block in model.layers:
        if not isinstance(block, FullWidthDecoder) or block.schedule != "WRR":
            continue
        group = block.layer_idx // 4
        if group not in cfg["update_groups"]:
            continue
        for projection in ("output", "output_gate"):
            p = getattr(block, projection).weight
            chosen[f"{group}.0.{projection}.weight"] = p
    if len(chosen) != 2 * len(cfg["update_groups"]):
        raise ValueError("Wrong number of trainable WRR projections")
    return chosen


@torch.no_grad()
def sync_sampler(source, destination):
    if source.keys() != destination.keys():
        raise ValueError("Incompatible sampler topology")
    changed = 0
    for name, p in source.items():
        dest = destination[name]
        if p.shape != dest.shape or p.data_ptr() == dest.data_ptr():
            raise ValueError("Incompatible or shared parameter")
        rounded = p.to(dest.dtype)
        if not torch.isfinite(rounded).all():
            raise ValueError("Invalid sampler weight")
        changed += int((rounded != dest).sum())
        dest.copy_(rounded)
    return changed


def new_training_model(checkpoint, cfg):
    from occ_distill.models.blocks import patch_gdn
    from occ_distill.evaluation.engine import Engine

    # Match the sampler's bfloat16 rounding and retained FP32 positional buffers.
    model = Engine(ROOT, group="Full", checkpoint=checkpoint).model
    patch_gdn(model)
    params = choose_params(model, cfg)
    original = torch.load(
        checkpoint / "training.pt", map_location="cpu", weights_only=True, mmap=True
    )["groups"]
    for key, p in params.items():
        p.data = original[key].to(device=p.device, dtype=torch.float32, copy=True)
    return model, params


def write_check(folder, checkpoint, params, step, updates, cfg):
    if shutil.disk_usage(folder.parent).free < 5 * 2**30:
        raise RuntimeError("Not enough disk to save the pilot checkpoint")
    folder.mkdir()
    original = torch.load(
        checkpoint / "training.pt", map_location="cpu", weights_only=True, mmap=True
    )["groups"]
    changes = {}
    for key, p in params.items():
        weight = p.detach().cpu()
        changes[key] = int((original[key].bfloat16() != weight.bfloat16()).sum())
        original[key] = weight
    if updates and not sum(changes.values()):
        raise RuntimeError("Optimizer updates did not alter a bfloat16 weight")
    path = folder / "training.pt"
    torch.save({"groups": original}, folder / "training.tmp")
    (folder / "training.tmp").replace(path)
    atomic_json(folder / "channel-selection.json", read(checkpoint / "channel-selection.json"))
    manifest = dict(
        step=step,
        updates=updates,
        parent_sha256=cfg["checkpoint_sha256"],
        training_sha256=sha256(path),
        changed_bfloat16=changes,
    )
    atomic_json(folder / "manifest.json", manifest)
    (folder / "READY").write_text("complete\n", encoding="utf-8")
    return manifest


def evaluate(engine, tokenizer, tasks, cfg, tag, step):
    results = []
    path = ROOT / "runs" / f"rollouts-{tag}.jsonl"
    with path.open("x", encoding="utf-8") as stream:
        for i, task in enumerate(tasks):
            if task["split"] != "policy_dev":
                raise ValueError("Only policy_dev is permitted for evaluation")
            r = sample(engine, tokenizer, task, "", cfg, cfg["dev_n"], cfg["seed"] + 100000 + i)
            stream.write(json.dumps(r, allow_nan=False) + "\n")
            stream.flush()
            results.append(r)
            if len(results) % 8 == 0:
                emit("rl_dev_progress", step=step, phase=tag, prompts=len(results))
    report = summarize(results)
    for name, stats in report.items():
        emit(f"rl_{tag}/{name}", step=step, **stats)
    if tag != "occ":
        emit("rl_dev", step=step, phase=tag, **report["all"])
    atomic_json(ROOT / "runs" / f"summary-{tag}.json", report)
    return report


def train(engine, tokenizer, plan, checkpoint, cfg, *, formula_bank=None):
    if bool(cfg.get("formula")) != bool(formula_bank):
        raise ValueError("Formula verifier allocation not confirmed")
    policy, params = new_training_model(checkpoint, cfg)
    reference, reference_params = new_training_model(checkpoint, cfg)
    dest = choose_params(engine.model, cfg)
    if sync_sampler(params, dest) or any(
        not torch.equal(ref, params[key]) or ref.data_ptr() == params[key].data_ptr()
        for key, ref in reference_params.items()
    ):
        raise RuntimeError("Initial policy or reference mismatch")
    for p in params.values():
        p.requires_grad_(True)
    if any(p.requires_grad for p in reference.parameters()):
        raise ValueError("Reference must remain frozen")
    if set(params.values()) != {p for p in policy.parameters() if p.requires_grad}:
        raise ValueError("Unplanned parameters are trainable")
    opt = torch.optim.AdamW(params.values(), lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=0)
    updates = skipped = 0
    counts = Counter()
    checked = set()
    records = []
    with (ROOT / "runs/rollouts-train.jsonl").open("x", encoding="utf-8") as stream:
        for step, (task, prefix) in enumerate(plan, 1):
            torch.cuda.reset_peak_memory_stats()
            record = sample(
                engine, tokenizer, task, prefix, cfg, cfg["train_n"], cfg["seed"] + step
            )
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            records.append(record)
            stats = metrics(record)
            domain = "math" if task["kind"] == "math" else "ledger"
            counts[domain] += 1
            if domain not in checked:
                replay = engine.score_completions(
                    [record["prompt_ids"]] * cfg["train_n"],
                    record["completion_ids"],
                    tokenizer.pad_token_id,
                    temperature=cfg["temperature"],
                )
                errors = [
                    abs(a - b)
                    for left, right in zip(replay, record["rollout_logprobs"], strict=True)
                    for a, b in zip(left, right, strict=True)
                ]
                emit(
                    "rl_replay",
                    step=step,
                    domain=domain,
                    max_error=max(errors),
                    mean_error=statistics.mean(errors),
                )
                if statistics.mean(errors) > cfg["max_eager_error"]:
                    raise ValueError("Graph sampler and eager replay disagree")
                checked.add(domain)
            emit("rl_sample", step=step, prompts=step, domain=domain, marker=bool(prefix), **stats)
            opt.zero_grad(set_to_none=True)
            data = {}
            applied = False
            process = None
            if cfg.get("gated_process", False) and not stats["mixed"]:
                process = fallback_record(task, record, tokenizer)
            gate_math = domain == "math" and cfg.get("verified_final_digits", False)
            numeric_group = None
            conflicts = 0
            branch = None
            branch_group = None
            if gate_math:
                numeric_group, conflicts = final_digits(
                    task, record, tokenizer, guard=cfg.get("calculation_guard", "lines")
                )
                if (
                    cfg.get("branch_tokens", 0)
                    and not prefix
                    and not numeric_group
                    and not process
                    and (not any(record["exact"]) or sum(record["exact"]) == conflicts)
                ):
                    branch = sample_branch(engine, tokenizer, task, cfg, step)
                    if branch is not None:
                        with (ROOT / "runs/rollouts-branch.jsonl").open(
                            "a", encoding="utf-8"
                        ) as file:
                            file.write(json.dumps(branch, allow_nan=False) + "\n")
                        branch_group = branch_digits(task, branch, tokenizer)
                        emit(
                            "rl_branch",
                            step=step,
                            eligible=branch_group is not None,
                            extra_tokens=sum(map(len, branch["completion_ids"])),
                            continuations=len(branch["responses"]),
                        )
            formula_group = None
            if formula_bank and domain == "math":
                from occ_distill.training.formula_rollout import sample as sample_program

                formula_group = sample_program(
                    engine,
                    tokenizer,
                    task,
                    cfg,
                    step,
                    formula_bank,
                    ROOT / "runs/rollouts-formula.jsonl",
                    replay=counts[domain] == 1,
                )
                if formula_group:
                    process = numeric_group = None
            masked = cfg.get("identifier_credit", False) and stats["mixed"] and domain == "ledger"
            action_mask = (
                identifier_credit(record, task["target"], tokenizer, ordered=task["ordered"])
                if masked
                else None
            )
            proposal = formula_group or process or numeric_group or branch_group or record
            dense = bool(numeric_group and cfg.get("trace_credit"))
            if dense:
                proposal = trace_credit.full_response(numeric_group, trace_credit.mode_for(cfg))
                if proposal["trace_credit"] == "contrast":
                    proposal["plan_contexts"] = plan_contrast.prompts(task, tokenizer)
            if action_mask is not None:
                proposal = dict(record, credit_mask=action_mask)
            if (
                (stats["mixed"] and not masked and not gate_math)
                or process is not None
                or action_mask is not None
                or numeric_group is not None
                or branch_group is not None
                or formula_group is not None
            ):
                paths = [] if dense else None
                data = backprop_group(
                    policy, reference, proposal, tokenizer.pad_token_id, cfg, paths=paths
                )
                if dense:
                    evidence = dict(step=step, id=task["id"], mode=cfg["trace_credit"], paths=paths)
                    if "plan_contexts" in proposal:
                        evidence["plan_sha256"] = plan_contrast.fingerprint(
                            proposal["plan_contexts"]
                        )
                    with (ROOT / "runs/trace-credit.jsonl").open("a", encoding="utf-8") as file:
                        file.write(json.dumps(evidence, allow_nan=False) + "\n")
                if data["clip_fraction"] <= cfg["max_clip_fraction"]:
                    if any(p.grad is None for p in params.values()):
                        raise RuntimeError("Missing selected policy gradients")
                    norm = torch.nn.utils.clip_grad_norm_(
                        list(params.values()),
                        cfg["gradient_clip"],
                        error_if_nonfinite=True,
                    )
                    if float(norm) <= 0:
                        raise ValueError("Mixed rewards yielded a zero gradient")
                    opt.step()
                    updates += 1
                    applied = True
                    data.update(
                        gradient_norm=float(norm), changed_bfloat16=sync_sampler(params, dest)
                    )
                else:
                    skipped += 1
            emit(
                "rl_train",
                step=step,
                domain=domain,
                updates=updates,
                applied=applied,
                process_group=process is not None,
                process_samples=len(process["indices"]) if process else 0,
                final_digit_group=numeric_group is not None,
                contradictory_successes=conflicts,
                formula_group=formula_group is not None,
                formula_samples=len(formula_group["indices"]) if formula_group else 0,
                branch_attempt=branch is not None,
                branch_group=branch_group is not None,
                branch_samples=len(branch_group["indices"]) if branch_group else 0,
                identifier_group=action_mask is not None,
                identifier_abstain=bool(masked and action_mask is None),
                parity_rejects=skipped,
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                **stats,
                **data,
            )
            if step % cfg["save_every"] == 0 or step == len(plan):
                recovery = ROOT / "recovery"
                recovery.mkdir(exist_ok=True)
                payload = {
                    "step": step,
                    "updates": updates,
                    "parity_rejects": skipped,
                    "weights": {k: p.detach().cpu() for k, p in params.items()},
                    "optimizer": opt.state_dict(),
                    "identity": digest(cfg),
                }
                torch.save(payload, recovery / "latest.tmp")
                (recovery / "latest.tmp").replace(recovery / "latest.pt")
                atomic_json(
                    recovery / "latest.json", dict(step=step, sha256=sha256(recovery / "latest.pt"))
                )
                del payload
    if not updates:
        raise RuntimeError("No verifiable mixed groups passed the policy checks")
    info = write_check(ROOT / "checkpoints/grpo", checkpoint, params, len(plan), updates, cfg)
    atomic_json(ROOT / "runs/summary-train.json", summarize(records))
    return info


def main():
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    cfg = read(args.profile)
    trace_credit.mode_for(cfg)
    checkpoint = args.checkpoint
    check_parent(checkpoint, cfg)
    model_path = Path((ROOT / "runs/model-path.txt").read_text().strip())
    source_identity(model_path, cfg)
    manifest = verify_inputs(
        ROOT / "data",
        ROOT / "data/evaluation",
        model_path / "tokenizer.json",
        cfg["manifest_sha256"],
    )
    splits = load_tasks(ROOT / "data", manifest)
    plan = make_plan(splits["policy"], cfg)
    from occ_distill.training.formula_rollout import prepare as prepare_formulas

    formula_bank = prepare_formulas(splits["policy"], plan, cfg)
    dev = sorted(
        splits["policy_dev"], key=lambda t: (t["kind"] != "math", len(t["prompt"]), t["id"])
    )
    atomic_json(
        ROOT / "runs/rl-profile.json",
        {"config": cfg, "plan": [(t["id"], p) for t, p in plan], "dev": [t["id"] for t in dev]},
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    torch.manual_seed(cfg["seed"])
    engine = Engine(ROOT, group="Full", checkpoint=checkpoint)
    before = evaluate(engine, tokenizer, dev, cfg, "before", 0)
    engine.release_batch()
    info = train(engine, tokenizer, plan, checkpoint, cfg, formula_bank=formula_bank)
    engine.close()
    gc.collect()
    torch.cuda.empty_cache()
    # Evaluate a full reload, so the test also verifies the exported artifact.
    restored = Engine(ROOT, group="Full", checkpoint=ROOT / "checkpoints/grpo")
    exported = torch.load(
        ROOT / "checkpoints/grpo/training.pt", map_location="cpu", mmap=True, weights_only=True
    )["groups"]
    for key, p in choose_params(restored.model, cfg).items():
        if not torch.equal(p.detach().cpu(), exported[key].to(p.dtype)):
            raise ValueError("Reloaded policy differs from exported weights")
    del exported, p
    after = evaluate(restored, tokenizer, dev, cfg, "after", len(plan))
    restored.close()
    report = {"checkpoint": info, "before": before, "after": after}
    if cfg["occ_control"]:
        control = Engine(ROOT)
        report["occ"] = evaluate(control, tokenizer, dev, cfg, "occ", 0)
        control.close()
    atomic_json(ROOT / "runs/rl-result.json", report)
    emit(
        "rl_complete",
        step=len(plan),
        updates=info["updates"],
        dev_before=before["all"]["sampled_accuracy"],
        dev_after=after["all"]["sampled_accuracy"],
    )


if __name__ == "__main__":
    tracking.start("grpo-pilot")
    try:
        main()
    finally:
        tracking.finish()
