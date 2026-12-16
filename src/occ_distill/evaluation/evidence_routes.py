"""Read-only, counterbalanced route choice, answerability and inference-time gate."""

import gc
import math
import time
import argparse
from pathlib import Path

import torch

from occ_distill.runtime import tracking
from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.paths import ROOT
from occ_distill.runtime.events import emit
from occ_distill.data.holdout_guard import digest
from occ_distill.data.evidence_routes import LABELS, make_routes, verify_routes
from occ_distill.evaluation.open_truth import chat_text
from occ_distill.evaluation.paired_reasoning import read, identities, equal_batches

NAMES = ("OCC", "W454", "W1004", "Loop", "RLL", "RL", "RLW")
EXTRA = ("Matched", "Conditioned")


def prepare(rows, encode):
    sequences = []
    words = {}
    for task, labels in LABELS.items():
        ids = [encode(" " + word) for word in labels]
        if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != len(labels):
            raise ValueError("Non-atomic response vocabulary")
        words[task] = [x[0] for x in ids]
    sizes = {t: set() for t in LABELS}
    for r in rows:
        t = r["task"]
        text = chat_text(r["prompt"]) + "Answer:"
        ids = encode(text)
        if not ids or any(
            encode(text + " " + label) != ids + [token]
            for label, token in zip(LABELS[t], words[t], strict=True)
        ):
            raise ValueError("Unstable response boundary")
        sizes[t].add(len(ids))
        sequences.append(ids)
    if any(len(k) != 1 for k in sizes.values()):
        raise ValueError("Unequal query lengths")
    return dict(prompts=sequences, allowed=words)


def profile(cfg, rows, plan):
    names = tuple(cfg["models"])
    if (
        names not in (NAMES, NAMES + EXTRA)
        or cfg["active_groups"] != [3, 4, 6, 7]
        or cfg["batch_size"] != 16
        or cfg["seed"] != 46218
        or len(plan["prompts"]) != len(rows)
        or set(plan["allowed"]) != set(LABELS)
        or cfg["design_sha256"] != verify_routes(rows)
        or cfg["token_plan_sha256"] != digest(plan)
        or cfg["models"]["OCC"] is not None
    ):
        raise ValueError("Unpinned design")
    if len({cfg["models"][k]["training.pt"] for k in names[1:]}) != len(names) - 1:
        raise ValueError("Duplicate model")
    for tag in EXTRA:
        if (
            tag in names
            and cfg["models"][tag]["folder"]
            != "annekov_sid_noise_test_20/checkpoints/" + tag.lower()
        ):
            raise ValueError("Unrecognized matched pair")


@torch.inference_mode()
def measure(engine, rows, plan, pad):
    results = [None] * len(rows)
    device = engine.model.embed_tokens.weight.device
    for task, words in plan["allowed"].items():
        choices = torch.tensor(words, device=device)
        subset = [(i, x) for i, x in enumerate(plan["prompts"]) if rows[i]["task"] == task]
        for batch in equal_batches(subset, 16):
            logits = engine.prefill([ids for _, ids in batch], 1, pad).float()
            allowed = logits.index_select(1, choices)
            logz = logits.logsumexp(-1)
            best, top = logits.max(-1)
            packed = torch.cat((allowed, logz[:, None], best[:, None]), dim=1).tolist()
            for (i, prompt), item, leader in zip(batch, packed, top.tolist(), strict=True):
                if (
                    results[i] is not None
                    or not all(map(math.isfinite, item))
                    or max(item[:-2]) > item[-1]
                    or item[-1] > item[-2] + 1e-5
                ):
                    raise ValueError("Invalid next-token distribution")
                results[i] = dict(
                    id=i,
                    task=task,
                    prompt=prompt,
                    logits=item[:-2],
                    logz=item[-2],
                    top_value=item[-1],
                    top=leader,
                )
    if None in results:
        raise ValueError("Missing query")
    return results


def actions(results, rows, plan):
    if len(results) != len(rows) or len(rows) % 2:
        raise ValueError("Unpaired route and sufficiency requests")
    out = []
    for j in range(0, len(rows), 2):
        pair = rows[j : j + 2]
        route, status = pair
        if not all(route[k] == status[k] for k in ("world", "role", "swap", "reverse")):
            raise ValueError("Different context")
        v = {}
        for i, k in enumerate(LABELS, j):
            x = results[i]
            if x["task"] != k or x["id"] != i or x["prompt"] != plan["prompts"][i]:
                raise ValueError("Incorrect result alignment")
            scores = x["logits"]
            words = plan["allowed"][k]
            if len(scores) != len(words):
                raise ValueError("Mismatched action set")
            top = x["top"]
            mass = sum(math.exp(min(1, z - x["logz"])) for z in scores)
            if (
                not all(math.isfinite(t) for t in [*scores, x["logz"], x["top_value"]])
                or not 0 <= mass <= 1.0001
                or x["top_value"] < max(scores)
                or x["top_value"] > x["logz"] + 1e-5
                or (top in words and scores[words.index(top)] != x["top_value"])
            ):
                raise ValueError("Corrupt logit or normalizer")
            # Match full-vocabulary argmax even at BF16 ties.
            v[k] = LABELS[k][max(range(len(scores)), key=lambda u: (scores[u], -words[u]))]
            v[k + "_tie"] = scores.count(max(scores)) > 1
            v[k + "_free"] = LABELS[k][words.index(top)] if top in words else "other"
            v[k + "_mass"] = mass
        v["forced"] = LABELS["route"][
            max(range(2), key=lambda u: (results[j]["logits"][u], -plan["allowed"]["route"][u]))
        ]
        v["gate"] = v["forced"] if v["enough"] == "yes" else "unknown"
        out.append({**{k: route[k] for k in ("world", "role", "swap", "reverse", "expected")}, **v})
    return out


def statistics(data):
    def share(f):
        return sum(f(x) for x in data) / len(data)

    return dict(
        route_accuracy=share(lambda x: x["route"] == x["expected"]),
        free_accuracy=share(lambda x: x["route_free"] == x["expected"]),
        gate_accuracy=share(lambda x: x["gate"] == x["expected"]),
        detection=share(lambda x: (x["enough"] == "yes") == (x["expected"] != "unknown")),
        action_mass=share(lambda x: x["route_mass"]),
    )


def main():
    from transformers import AutoTokenizer

    from occ_distill.evaluation.engine import Engine
    from occ_distill.training.loop_recovery import source_identity

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, type=Path)
    cfg = read(parser.parse_args().profile)
    out = ROOT / "runs"
    path = Path((out / "model-path.txt").read_text().strip())
    source_identity(path, cfg)
    if sha256(path / "tokenizer.json") != cfg["tokenizer_sha256"]:
        raise ValueError("Tokenizer changed")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    rows = make_routes()
    plan = prepare(rows, lambda text: tokenizer.encode(text, add_special_tokens=False))
    profile(cfg, rows, plan)
    weights = identities(cfg, ROOT.parent)
    for row in rows[:2]:
        query = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if query != chat_text(row["prompt"]):
            raise ValueError("Chat template changed")
    torch.manual_seed(cfg["seed"])
    atomic_json(out / "probe-config.json", cfg)
    summaries = {}
    for j, (tag, folder) in enumerate(weights.items(), 1):
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        engine = Engine(ROOT) if folder is None else Engine(ROOT, group="Full", checkpoint=folder)
        try:
            scores = measure(engine, rows, plan, tokenizer.pad_token_id)
        finally:
            engine.close()
            del engine
            gc.collect()
            torch.cuda.empty_cache()
        stats = statistics(actions(scores, rows, plan))
        file = out / ("evidence-" + tag + ".json")
        atomic_json(file, scores)
        summaries[tag] = dict(rows=len(scores), sha256=sha256(file), stats=stats)
        emit(
            "probe_progress",
            step=j,
            model=tag,
            examples=len(rows),
            elapsed=time.monotonic() - start,
            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
            **stats,
        )
    atomic_json(out / "probe-results.json", dict(models=summaries))
    emit("probe_complete", step=len(weights), models=len(weights), examples=len(rows))


if __name__ == "__main__":
    tracking.start("evidence-routes")
    try:
        main()
    finally:
        tracking.finish()
