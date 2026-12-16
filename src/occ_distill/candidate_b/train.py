"""Fixed-budget B training. No network, training or allocation on module import."""

import gc
import time
from collections import Counter

import torch

from .data import denominators
from .model import Student
from .study import dev_metrics
from .engine import update, measure, optimizer, initialize
from .packing import export, restore, descriptor
from .protocol import MASKS, read, route_plan
from .artifacts import Checkpoint, atomic, log_record, check_space


def progress(root, phase, done, total, **more):
    row = dict(phase=phase, done=done, total=total, **more)
    atomic(root / "runs/progress.json", row)
    print(row, flush=True)


def dev_sample(corpus, n):
    count = Counter()
    for u in corpus.units["dev"]:
        if count[u["domain"]] < n:
            count[u["domain"]] += 1
            yield u


def validate_dev(teacher, student, corpus, c, *, output=None):
    counter = Counter()
    rows = list(dev_sample(corpus, c["dev_per_domain"]))
    study = c.get("study")
    ablate = bool(study and study["dev_ablation"])
    paired = []
    for j, u in enumerate(rows):
        route = MASKS[1 + (j % 25)]
        _, scores = measure(teacher, student, corpus, u, c, [(), route], compare_bridge=ablate)
        if study:
            paired.append(
                dict(
                    domain=u["domain"],
                    id=u["rows"][0]["sha"],
                    route=route,
                    verified_positions=denominators(u)[2],
                    full=scores[()],
                    short=scores[route],
                    **({"bypass": scores["bypass"]} if ablate else {}),
                )
            )
        for k in ("KL", "CE_text", "CE_answer", "task_failure"):
            counter["dev/full/" + k] += scores[()][k]
            counter["dev/short/" + k] += scores[route][k]
    result = {k: v / len(rows) for k, v in counter.items()}
    if study:
        result.update(dev_metrics(paired, c))
        if output is not None:
            atomic(output, dict(rows=paired, metrics=result))
    return result


def train(root, c, teacher, corpus, identity, exp):
    interval = c["checkpoint_interval"]
    save = Checkpoint(root, identity) if interval else None
    torch.manual_seed(c["seed"])
    routes = route_plan(c)
    proof = save.current() if save is not None else None
    if proof:
        student = Student(teacher, None, c["seed"], ranks=c.get("rank_grid"))
        opt = optimizer(student, c) if proof["step"] < c["steps"] else None
        start, tokens = save.restore(student, opt)
        if sum(r["n"] for u in corpus.units["train"][:start] for r in u["rows"]) != tokens:
            raise ValueError("inconsistent resume offset")
        progress(root, "resume", start, c["steps"], tokens=tokens)
    else:
        progress(root, "svd", 0, c["calibration_tokens"])
        if "rank_transfer" in c:
            from .rank_transfer import paired_initialization

            student = paired_initialization(teacher, corpus, c, root, exp)
        else:
            student = initialize(teacher, corpus, c)
        opt = optimizer(student, c)
        start = tokens = 0
    history = root / "runs/steps.jsonl"
    torch.cuda.reset_peak_memory_stats()
    for unit, route in zip(corpus.units["train"][start:], routes[start:], strict=True):
        step = unit["step"]
        t = time.perf_counter()
        metrics = update(teacher, student, opt, corpus, unit, c, route)
        elapsed = time.perf_counter() - t
        n = sum(r["n"] for r in unit["rows"])
        tokens += n
        metrics.update(
            nonpad_tokens=tokens,
            tokens_per_second=n / elapsed,
            seconds=elapsed,
            peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
        )
        if step in c["validation_steps"]:
            opt.zero_grad(set_to_none=True)
            metrics.update(
                validate_dev(
                    teacher,
                    student,
                    corpus,
                    c,
                    output=root / "runs" / "dev_ablation" / f"{step:06d}.json",
                )
            )
        if save is not None and (step % interval == 0 or step == c["steps"]):
            opt.zero_grad(set_to_none=True)
            save.save(student, opt, step, tokens)
        log_record(history, dict(step=step, skipped=route, domain=unit["domain"], **metrics))
        if step == 1 or step % c["log_interval"] == 0 or step in c["validation_steps"]:
            exp.log_metrics(metrics, step=step)
            progress(
                root,
                "distillation",
                step,
                c["steps"],
                tokens=tokens,
                loss=metrics["loss"],
                visits=metrics["visits"],
                peak_GiB=metrics["peak_GiB"],
            )
    if tokens != corpus.meta["partitions"]["train"]["tokens"]:
        raise RuntimeError("not all examples accounted for")
    if opt is not None:
        opt.zero_grad(set_to_none=True)
    del opt
    gc.collect()
    torch.cuda.empty_cache()
    return student.eval().requires_grad_(False).bfloat16()


def prepare_export(root, c, teacher, corpus, identity, exp):
    folder = root / "exports"
    folder.mkdir(exist_ok=True)
    receipt = folder / "student.json"
    if receipt.exists():
        info = read(receipt)
        if info["identity"] != identity:
            raise ValueError("wrong export")
        student = Student(teacher, None, ranks=c.get("rank_grid")).bfloat16()
    else:
        student = train(root, c, teacher, corpus, identity, exp)
        check_space(root, 12)
        info = {"identity": identity}
        for key in ("bf16", "packed"):
            info[key] = export(student, folder / (key + ".safetensors"), packed=key == "packed")
        atomic(receipt, info)
    if descriptor(folder / "bf16.safetensors") != info["bf16"]:
        raise ValueError("bad BF16 archive")
    student = restore(student, folder / "packed.safetensors", info["packed"], packed=True)
    progress(root, "export", 2, 2)
    return student, info
