"""Frozen Candidate B. Change only the selected precision assignment, with identical arithmetic."""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from candidate_plan import (
    EMB,
    FILES,
    KEYS,
    NATIVE,
    PACKED,
    PANEL,
    budget,
    header,
    job,
    run_name,
    schedule,
    specification,
)
from cuda_run import DEVICE, pack, runtime
from kblocks import unpack
from layout import byte_count, check
from loop60 import cpu_blocks, install, rotary
from tracking import HERE, now, seal, sha, start, write

PLAN_SHA = "5cf0efb25afcff4b031f2ffce6d0aa75bff123f2c657302ce4dd4c3b1c3c4c0c"
CONFIG_SHA = "d561f4ebf788ee812117caf294ecf43b64bc206b2c702b3b3d4269e68a50f72a"


def preflight(source):
    check(
        sha(HERE / "b-plan.json") == PLAN_SHA and sha(HERE / "b-panel.json") == PANEL,
        "candidate protocol",
    )
    check(sha(HERE / "text-config.json") == CONFIG_SHA, "candidate config")
    check(source.resolve(strict=True) == source, "source path")
    for k, v in FILES.items():
        p = source / k
        check(p.resolve(strict=True) == p and sha(p) == v, "candidate checkpoint")
    offset, w = header(source / "bf16.safetensors")
    _, p = header(source / "packed.safetensors")
    _, r = header(source / "router.safetensors")
    totals = budget(w, p, r)
    check(
        json.loads((HERE / "b-plan.json").read_bytes())
        == json.loads(json.dumps(specification(totals))),
        "unregistered arm",
    )
    for tag in KEYS:
        config = json.loads((HERE / (run_name(tag) + ".json")).read_bytes())
        check(config == job(tag, totals), "run config drift")
    return offset, w, totals


def kbank(source, offset, w, dispatch):
    spec = {}
    for tag in KEYS:
        for key, kind in schedule(tag).items():
            if kind not in ("Q4_K", "Q6_K"):
                continue
            t = w[key]
            spec[key, kind] = (
                offset + t["data_offsets"][0],
                t["shape"][::-1],
                12 if kind == "Q4_K" else 14,
            )
    with (source / "bf16.safetensors").open("rb") as f:
        return pack(runtime(dispatch), SimpleNamespace(fd=f.fileno()), spec)


def groups(rows):
    import torch

    for limit in (128, 256, 384, 512):
        ordered = [r for r in rows if limit - 128 < len(r["tokens"]) <= limit]
        for j in range(0, len(ordered), 10):
            batch = ordered[j : j + 10]
            n = max(len(r["tokens"]) for r in batch) - 1
            ids = torch.zeros(len(batch), n, dtype=torch.long, device=DEVICE)
            valid = torch.zeros_like(ids, dtype=torch.bool)
            for i, r in enumerate(batch):
                tokens = r["tokens"]
                ids[i, : len(tokens) - 1] = torch.tensor(tokens[:-1], device=DEVICE)
                valid[i, : len(tokens) - 1] = True
            pos = torch.arange(n, device=DEVICE)
            mask = (pos[:, None] >= pos)[None, None] & valid[:, None, None, :]
            yield dict(ids=ids, valid=valid, mask=mask, pos=pos, rows=batch)


class Matrices:
    def __init__(self, src, packed, bank, offsets, w):
        self.bf = src
        self.prev = packed
        self.bank = bank
        self.offsets = offsets
        self.w = w
        self.mapping = {tag: schedule(tag) for tag in KEYS}
        self.cache = {}

    def projection(self, name, kind):
        import torch

        from occ_distill.candidate_b.packing import decode
        from occ_distill.models.tied_vocab import fit

        if kind == "BF16":
            return self.bf.get_tensor(name).to(DEVICE)
        if kind == self.mapping[PACKED][name]:
            raw = self.prev.get_tensor(name)
            scale = self.prev.get_tensor(name + ".scale")
            return decode(raw, scale, 8 if kind == "W8" else 6).to(DEVICE)
        rows, cols = self.w[name]["shape"]
        t = torch.empty(rows, cols, dtype=torch.bfloat16, device=DEVICE)
        if kind == "W8":
            f = self.bf.get_tensor(name)
            for i in range(0, rows, 1024):
                quant, scale = fit(f[i : i + 1024].to(DEVICE))
                t[i : i + 1024] = decode(quant, scale, 8)
            return t
        check(kind in ("Q4_K", "Q6_K"), "unsupported scheme")
        k = 12 if kind == "Q4_K" else 14
        stride = byte_count((cols, 1), k)
        for i in range(0, rows, 4096):
            n = min(rows - i, 4096)
            raw = os.pread(self.bank.fd, n * stride, self.offsets[name, kind] + i * stride)
            check(len(raw) == n * stride, "missing rows")
            t[i : i + n].copy_(torch.from_numpy(unpack(raw, k)).view(n, cols))
        return t

    def get(self, name, tag):
        kind = self.mapping[tag][name]
        if (name, kind) not in self.cache:
            self.cache[name, kind] = self.projection(name, kind)
        return self.cache[name, kind]


def compute(matrices, groups_, tag, blocks):
    import torch
    from torch.nn import functional as F
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    from occ_distill.candidate_b.model import Student

    config = hf.Qwen3_5TextConfig(**json.loads((HERE / "text-config.json").read_bytes()))
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        student = Student(hf.Qwen3_5TextModel(config), None).bfloat16().eval().requires_grad_(False)
    rot = rotary(hf, config, DEVICE)
    table = matrices.get(EMB, tag)
    for item in groups_:
        item["states"] = F.embedding(item["ids"], table)
    for g in range(8):
        cell = student.cells[g]
        attn = student.attention[g]
        movable = []
        for prefix, module in ((f"cells.{g}.", cell), (f"attention.{g}.", attn)):
            for addr in module.state_dict():
                full = prefix + addr
                if full in matrices.mapping[PACKED]:
                    movable.append((module, addr, full))
                else:
                    value = matrices.bf.get_tensor(full)
                    check(
                        torch.equal(value, matrices.prev.get_tensor(full)),
                        "non-intervention weight changed",
                    )
                    install(module, addr, value.to(DEVICE))
        check(len(movable) == 13, "block coverage")
        for module, addr, full in movable:
            install(module, addr, matrices.get(full, tag))
        for item in groups_:
            state = blocks.State()
            x = h = item["states"]
            rope = rot(h, item["pos"][None, None].expand(3, len(h), -1))
            for d in range(3):
                if d:
                    h = torch.lerp(h, x, cell.mix[d - 1].to(h.dtype).tanh())
                h = cell.visit(h, d, state, item["valid"], False, blocks.gdn_forward)[0]
            h = blocks.block_forward(attn, h, state, item["valid"], item["mask"], rope)
            check(bool(torch.isfinite(h).all()), "nonfinite state")
            item["states"] = h
        cell.to("meta")
        attn.to("meta")
        print(now(), "candidate group", g, flush=True)
    return table


def score(matrices, table, groups_, exp, tag, refs):
    import torch
    from torch.nn import functional as F

    norm = matrices.bf.get_tensor("norm.weight")
    check(torch.equal(norm, matrices.prev.get_tensor("norm.weight")), "normalizer mismatch")
    weight = 1 + norm.to(DEVICE).float()
    all_scores = {}
    for part, step in (("replay", 30), ("new", 90)):
        subset = [q for q in groups_ if q["part"] == part]
        questions = [r for q in subset for r in q["rows"]]
        check(len(questions) == (30 if part == "replay" else 60), "split coverage")
        labels = torch.tensor(
            [r["tokens"][j + 1] for r in questions for j in r["positions"]], device=DEVICE
        )
        check(len(labels) == (1124 if part == "replay" else 2561), "position coverage")
        hidden = torch.cat(
            [q["states"][i, r["positions"]] for q in subset for i, r in enumerate(q["rows"])]
        )
        hidden = (weight * F.rms_norm(hidden.float(), (2560,), eps=1e-6)).bfloat16()
        reference, teacher = refs.setdefault(part, ([], []))
        check((not reference) == (tag == NATIVE), "reference order")
        arrays = []
        for j in range(0, len(labels), 128):
            i = j // 128
            y = labels[j : j + 128]
            logits = F.linear(hidden[j : j + 128], table).float().log_softmax(-1)
            pred = logits.argmax(-1)
            if tag == NATIVE:
                reference.append(logits)
                teacher.append(pred)
            logp = reference[i]
            kl = (logp.exp() * (logp - logits)).sum(-1)
            ce = -logits[torch.arange(len(y), device=DEVICE), y]
            arrays.append(
                torch.stack(
                    (
                        kl,
                        ce,
                        (pred == teacher[i]).float(),
                        (pred == y).float(),
                        (y != 248046).float(),
                    ),
                    dim=1,
                ).cpu()
            )
        values = torch.cat(arrays).numpy()
        check(np.isfinite(values).all() and values[:, 0].min() > -1e-4, "invalid score")
        rows = []
        offset = 0
        for r in questions:
            n = len(r["positions"])
            seq = values[offset : offset + n].astype("d")
            offset += n
            keep = seq[:, 4] > 0
            rows.append(
                dict(
                    uid=r["id"],
                    task=r["domain"],
                    n=n,
                    kl=float(seq[:, 0].mean()),
                    content_kl=float(seq[keep, 0].mean()) if keep.any() else None,
                    ce=float(seq[:, 1].mean()),
                    match=float(seq[:, 2].mean()),
                    correct=float(seq[:, 3].mean()),
                    n_content=int(keep.sum()),
                )
            )
        check(offset == len(labels), "unconsumed labels")
        if part == "replay" and tag in (NATIVE, PACKED):
            delta = mean(
                abs(r["ce"] - q["prior"][tag]) for r, q in zip(rows, questions, strict=True)
            )
            print("anchor", tag, delta, flush=True)
            check(delta < 0.15, "anchor replay mismatch")
        avg = {
            f"{part}/{k}": mean(r[k] for r in rows if r[k] is not None)
            for k in ("kl", "ce", "match", "correct", "content_kl")
        }
        exp.log_metrics(avg, step=step)
        print(now(), "scored", part, tag, avg[f"{part}/kl"], flush=True)
        all_scores[part] = dict(rows=rows, metrics=avg, step=step)
        exp.log_metric("evaluated_questions", step, step=step)

    return all_scores


def main(dispatch, out):
    import torch
    from safetensors import safe_open
    from torch.nn import functional as F

    src = dispatch.parent / "artifacts/annenkov_innovation_sid_test2/exports"
    check(
        DEVICE in ("cpu", "cuda") and torch.cuda.is_available() == (DEVICE == "cuda"),
        "mismatched allocation",
    )
    torch.set_num_threads(5 if DEVICE == "cuda" else 8)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    check(os.environ["OCC_DISTILL_RUN_NAME"] == run_name(NATIVE), "scheduler label")
    check(
        all(
            (out / run_name(k)).resolve() == out / run_name(k) and not (out / run_name(k)).exists()
            for k in KEYS
        ),
        "result conflict",
    )
    offset, w, totals = preflight(src)
    panel = json.loads((HERE / "b-panel.json").read_bytes())
    normal = F.linear

    def fp32_linear(x, w, bias=None):
        if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or x.shape[-1] <= 1:
            return normal(x, w, bias)
        return normal(x.float(), w.float(), bias.float() if bias is not None else None).bfloat16()

    parts = [dict(q, part=k) for k in ("replay", "new") for q in groups(panel[k])]
    refs = {}
    blocks = cpu_blocks()
    with (
        safe_open(str(src / "bf16.safetensors"), framework="pt", device="cpu") as a,
        safe_open(str(src / "packed.safetensors"), framework="pt", device="cpu") as b,
        patch.object(F, "linear", fp32_linear) if DEVICE == "cpu" else nullcontext(),
    ):
        matrices = None
        for tag in KEYS:
            name = run_name(tag)
            os.environ["OCC_DISTILL_RUN_NAME"] = name
            root = out / name
            root.mkdir(mode=0o700)
            config = job(tag, totals)
            config_sha = sha(HERE / (name + ".json"))
            params = dict(
                variant=tag,
                panel_sha256=PANEL,
                plan_sha256=PLAN_SHA,
                config_sha256=config_sha,
                device=DEVICE,
                questions=90,
                positions=3685,
                training_steps=0,
                router_active=False,
                tensor_bytes_with_router=totals[tag],
                bf16_sha256=FILES["bf16.safetensors"],
                packed_sha256=FILES["packed.safetensors"],
                scan="torch_chunk_gated_delta_rule",
                reference=run_name(NATIVE),
                control=config["control"] or "self",
                full_visits=24,
            )
            exp = start(root, name, params, local=False)
            try:
                if matrices is None:
                    tensors, offsets = kbank(src, offset, w, dispatch)
                    packed_meta = dict(sha256=sha(tensors.path), bytes=tensors.size, models=totals)
                    matrices = Matrices(a, b, tensors, offsets, w)
                write(root / "quantized.json", packed_meta)
                table = compute(matrices, parts, tag, blocks)
                answer = score(matrices, table, parts, exp, tag, refs)
                for q in parts:
                    del q["states"]
                write(root / "results.json", dict(config=config, scores=answer))
                exp.log_metric("tensor_bytes", totals[tag], step=90)
                exp.log_metric("probe_complete", 1, step=90)
            finally:
                exp.end()
            seal(root)
            print("verified", name, flush=True)
        tensors.close()
