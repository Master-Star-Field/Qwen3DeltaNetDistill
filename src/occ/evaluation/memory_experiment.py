"""Run a parameter-matched memory pilot and record metrics by model, task and seed."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from occ.evaluation.associative import VOCAB, batch
from occ.evaluation.text_retrieval import (
    HOTPOT_SENTENCES,
    SQUAD_SENTENCES,
    load_features,
    text_batch,
)
from occ.models.gated_delta import VARIANTS, MemoryLayers, rms

INPUT = 384
BUDGET = 5_000_000
MODEL_BUDGETS = {"stack3_half": BUDGET // 2}
TASKS = {
    "mqar": (8, 0, [(12, 0), (32, 0)]),
    "overwrite": (12, 4, [(32, 8)]),
    "graph": (4, 3, [(4, 3), (8, 3)]),
    "swaps": (4, 4, [(6, 5), (8, 8), (8, 16), (8, 32)]),
}


class MemoryModel(nn.Module):
    def __init__(self, variant):
        super().__init__()
        depth = 3 if variant.startswith("stack3") else 1
        width = 22 if depth == 3 else 64
        if variant == "stack3_half":
            width //= 2
        conv = VARIANTS[variant][0].startswith("conv")
        fixed = depth * (2 + (7 * width if conv else 0))
        budget = MODEL_BUDGETS.get(variant, BUDGET)
        hidden = round((budget - fixed) / (INPUT + VOCAB + depth * (5 * width + 2)))
        self.input = nn.Linear(INPUT, hidden, bias=False)
        self.core = MemoryLayers(variant, hidden, width)
        self.output = nn.Linear(hidden, VOCAB, bias=False)

    def forward(self, x, positions, mask=None):
        h, _ = self.core(self.input(x), mask=mask)
        rows = torch.arange(x.size(0), device=x.device)[:, None]
        return self.output(rms(h[rows, positions]))


def synthetic(model, task, size, changes, count, rng, device):
    ids, positions, targets = batch(task, size, changes, count, rng, device)
    x = F.one_hot(ids, INPUT).float()
    logits = model(x, positions)
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten()), (
        logits.argmax(-1).eq(targets).sum().item(),
        targets.numel(),
    )


def text_score(model, rows, device, task):
    slots = HOTPOT_SENTENCES if task == "hotpot" else SQUAD_SENTENCES
    x, positions, mask, valid, labels = text_batch(rows, device, slots)
    logits = model(x, positions[:, None], mask)[:, 0, : valid.size(1)]
    logits = logits.masked_fill(~valid, -torch.inf)
    if task == "hotpot":
        loss = logits.logsumexp(-1) - logits.masked_fill(~labels, 0).sum(-1) / 2
        hits = labels.gather(-1, logits.topk(2).indices).all(-1).sum().item()
    else:
        loss = logits.logsumexp(-1) - logits.masked_fill(~labels, -torch.inf).logsumexp(-1)
        hits = labels.gather(-1, logits.argmax(-1, keepdim=True)).sum().item()
    return loss.mean(), (hits, len(rows))


def run(args, variant, task, seed, features, comet):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = MemoryModel(variant).to(args.device)
    params = sum(p.numel() for p in model.parameters())
    assert abs(params - MODEL_BUDGETS.get(variant, BUDGET)) <= 500
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.99))
    setting = TASKS.get(task)
    for step in range(args.steps):
        if setting:
            size, changes, _ = setting
            loss, _ = synthetic(model, task, size, changes, args.batch, rng, args.device)
        else:
            loss, _ = text_score(model, rng.choices(features[0], k=args.batch), args.device, task)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0:
            row = {
                "variant": variant,
                "task": task,
                "seed": seed,
                "step": step,
                "loss": float(loss.detach()),
            }
            print(json.dumps(row), flush=True)
            if comet:
                comet.log_metric(f"{variant}/{task}/{seed}/loss", row["loss"], step=step)
    model.eval()
    rows = []
    with torch.no_grad():
        for size, changes in setting[2] if setting else [(None, None)]:
            generator = random.Random(34918)
            if setting:
                source = (
                    synthetic(model, task, size, changes, args.batch, generator, args.device)[1]
                    for _ in range(args.eval_batches)
                )
            else:
                source = (
                    text_score(model, features[1][i : i + args.batch], args.device, task)[1]
                    for i in range(0, len(features[1]), args.batch)
                )
            counts = list(source)
            hits = sum(pair[0] for pair in counts)
            total = sum(pair[1] for pair in counts)
            row = dict(
                variant=variant,
                task=task,
                seed=seed,
                params=params,
                size=size,
                changes=changes,
                hits=hits,
                total=total,
                accuracy=hits / total,
            )
            rows.append(row)
            if comet:
                comet.log_metric(f"{variant}/{task}/{seed}/{size}/{changes}/accuracy", hits / total)
    return rows, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(VARIANTS),
        default=[variant for variant in VARIANTS if variant not in MODEL_BUDGETS],
    )
    parser.add_argument(
        "--tasks", nargs="+", choices=[*TASKS, "squad", "hotpot"], default=[*TASKS, "squad"]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 41])
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--eval-batches", type=int, default=18)
    parser.add_argument("--text-train", type=int, default=4096)
    parser.add_argument("--text-eval", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--comet", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.comet and not args.smoke:
        parser.error("Use --comet for experiments or --smoke for isolated local checks")
    comet = None
    if args.comet:
        import os

        import comet_ml

        if os.environ.get("COMET_MODE") != "online":
            parser.error("COMET_MODE must be online")
        comet = comet_ml.start(
            workspace=os.environ["COMET_WORKSPACE"],
            project_name=os.environ["COMET_PROJECT_NAME"],
            online=True,
        )
        print(f"comet_url={comet.url}", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str), encoding="utf-8")
    text_features = {
        task: load_features(args.output, args.text_train, args.text_eval, args.device, task)
        for task in args.tasks
        if task not in TASKS
    }
    if args.device == "cpu":
        torch.set_num_threads(2)
    for variant in args.models:
        for task in args.tasks:
            for seed in args.seeds:
                rows, model = run(args, variant, task, seed, text_features.get(task), comet)
                with (args.output / "metrics.jsonl").open("a", encoding="utf-8") as file:
                    for row in rows:
                        print(json.dumps(row), file=file)
                        print(json.dumps(row), flush=True)
                if not args.smoke:
                    torch.save(model.state_dict(), args.output / f"{variant}-{task}-{seed}.pt")
    if comet:
        comet.end()
    with (args.output / "sha256.txt").open("w", encoding="utf-8") as file:
        for path in sorted(args.output.iterdir()):
            if path.name != "sha256.txt" and path.is_file():
                with path.open("rb") as source:
                    sha = hashlib.sha256()
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        sha.update(chunk)
                print(sha.hexdigest(), path.name, file=file)


if __name__ == "__main__":
    main()
