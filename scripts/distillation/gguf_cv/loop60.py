"""Test GGUF precision maps on the frozen Loop-60 with consistent arithmetic."""

import json
import math
import os
from statistics import mean

import numpy as np
from cuda_run import DEVICE, Memory, download, pack, runtime
from kblocks import unpack
from layout import LIMIT, byte_count, check, plan
from tracking import HERE, now, seal, sha, start, write

GDN = {
    "in_proj_qkv": "attn_qkv",
    "in_proj_z": "attn_gate",
    "out_proj": "ssm_out",
    "gate_proj": "ffn_gate",
    "up_proj": "ffn_up",
    "down_proj": "ffn_down",
}
ATTN = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}
URL = "https://huggingface.co/MasterGF64y5e6y/OCC-compact/resolve/35ae035ae54deb25a7b8b8b57ef116c35b18bc3d/loop-60/model.safetensors"
PANEL = "3c69a24513ad78968b91fd609984236b1fd84b4cc69e7f57dbfc1d1da8f042ce"
SIGNATURE = "be4722e10005a52dc5193b2ba809e3ea83ec9f463f33486973742bf736f2c00c"
SIZES = {
    "Ref60": 4070603040,
    "flat4": 2372770080,
    "release": 2701566240,
    "flip": 2701566240,
    "boost_qkv": 2769150240,
    "boost_out": 2769150240,
}


def keys():
    yield "token_embd.weight", "embed_tokens", None
    for g in range(8):
        for d in range(3):
            for k, f in GDN.items():
                yield f"blk.{4 * g + d}.{f}.weight", f"layers.{2 * g}.projections.{k}", d
        for k, f in ATTN.items():
            yield f"blk.{4 * g + 3}.{f}.weight", f"layers.{2 * g + 1}.{k}", None


def maps(src):
    chosen = {}
    for tag in SIZES:
        if tag == "Ref60":
            continue
        mapping = plan(src, tag)[0]
        chosen[tag] = {name: mapping[name] for name, _, _ in keys()}
        check(len(chosen[tag]) == 201, "projection count")
        amount = sum(byte_count(src.tensors[name].dims, t) for name, t in chosen[tag].items())
        check(amount + 9787680 == SIZES[tag] <= LIMIT, "bytes")
    return chosen


def original(reader, key, d):
    import torch

    bank = reader.get_tensor(key + ".bank")
    step = reader.get_tensor(key + ".step")
    if d is not None:
        bank = bank[d]
    if bank.dtype == torch.uint8:
        a, b, c = bank.unbind(0)
        last = (a >> 6) | ((b >> 4) & 12) | ((c >> 2) & 48)
        codes = torch.stack((a & 63, b & 63, c & 63, last), -1)
        bank = ((codes ^ 32).to(torch.int8) - 32).flatten(-2)
    check(
        bank.dtype == torch.int8
        and bank.ndim == 2
        and step.shape == (bank.shape[0], bank.shape[1] // 64),
        "packed shape",
    )
    pieces = []
    for i in range(0, len(bank), 4096):
        w = bank[i : i + 4096].view(-1, 64).float() * step[i : i + 4096].reshape(-1, 1).float()
        pieces.append(w.bfloat16().view(-1, bank.shape[1]))
    return torch.cat(pieces)


def install(module, key, x):
    import torch

    addr, _, name = key.rpartition(".")
    target = module.get_submodule(addr) if addr else module
    check(getattr(target, name).shape == x.shape, "unexpected weight")
    if name in target._parameters:
        x = torch.nn.Parameter(x, requires_grad=False)
    setattr(target, name, x)


def rotary(hf, config, device):
    """Recreate nonpersistent RoPE buffers outside meta, then move them with the module."""
    return hf.Qwen3_5TextRotaryEmbedding(config).to(device)


def cpu_scan(q, k, v, **args):
    """Same PyTorch scan and Q/K head replication as the archived reference."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    replicas, remainder = divmod(v.shape[2], k.shape[2])
    check(not remainder and replicas > 0, "linear head geometry")
    if replicas > 1:
        q, k = (a.repeat_interleave(replicas, dim=2) for a in (q, k))
    return hf.torch_chunk_gated_delta_rule(q, k, v, **args)


def cpu_blocks():
    """Inject the CPU reference only during import, preserving the original blocks."""
    import sys
    from types import ModuleType

    reference = ModuleType("fla.ops.gated_delta_rule")
    reference.chunk_gated_delta_rule = cpu_scan
    key = reference.__name__
    old = sys.modules.get(key)
    sys.modules[key] = reference
    try:
        from occ_distill.models import blocks
    finally:
        if old is not None:
            sys.modules[key] = old
        else:
            del sys.modules[key]
    check(blocks.chunk_gated_delta_rule is cpu_scan, "unexpected GDN backend")
    return blocks


def run(dispatch, out, src):
    from unittest.mock import patch

    import torch
    from torch.nn import functional as F

    if DEVICE == "cuda":
        check(torch.cuda.is_available(), "no CUDA device")
        return evaluate(dispatch, out, src, cpu_blocks())
    check(not torch.cuda.is_available(), "CPU worker with GPU")
    normal = F.linear

    def fp32_linear(x, w, bias=None):
        if x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or x.shape[-1] <= 1:
            return normal(x, w, bias)
        return normal(x.float(), w.float(), bias.float() if bias is not None else None).bfloat16()

    blocks = cpu_blocks()
    with patch.object(F, "linear", fp32_linear):
        return evaluate(dispatch, out, src, blocks)


def evaluate(dispatch, out, src, blocks):
    import torch
    from safetensors import safe_open
    from torch.nn import functional as F
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    from occ_distill.candidate_b.model import Student

    check(sha(HERE / "loop-panel.json") == PANEL, "loop panel")
    check(
        sha(HERE / "text-config.json")
        == "d561f4ebf788ee812117caf294ecf43b64bc206b2c702b3b3d4269e68a50f72a",
        "loop config",
    )
    torch.set_num_threads(5 if DEVICE == "cuda" else 12)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    panels = json.loads((HERE / "loop-panel.json").read_bytes())
    choices = maps(src)
    name = "annenkov_cv_16"
    os.environ["OCC_DISTILL_RUN_NAME"] = name
    root = out / name
    check(root.resolve() == root, "loop root")
    root.mkdir(mode=0o700)
    path = download("Loop60", URL, 4070649200, SIGNATURE)
    params = dict(
        variant="Loop60-precision",
        scan="torch_chunk_gated_delta_rule",
        plan_sha256=sha(HERE / "plan-transfer.json"),
        device=DEVICE,
        matmul="fp32-then-bf16" if DEVICE == "cpu" else "bf16",
        training_steps=0,
        questions=30,
        positions=1124,
        panel=PANEL,
        checkpoint=SIGNATURE,
        scope="30 dev, 6 per domain",
        methods=",".join(SIZES),
    )
    exp = start(root, name, params, local=False)
    try:
        frozen = Memory("decoded", sum(math.prod(src.tensors[n].dims) * 2 for n, _, _ in keys()))
        starts = {}
        spec = {}
        small = {}
        with safe_open(str(path.path), framework="pt", device="cpu") as f:
            off = 0
            for n, key, d in keys():
                w = original(f, key, d)
                dims = src.tensors[n].dims
                check(tuple(w.shape) == dims[::-1], "matrix orientation")
                starts[n] = off
                frozen.put(off, w.view(torch.uint16).numpy().tobytes())
                for k in sorted({p[n] for p in choices.values()}):
                    spec[n, k] = (off, dims, k)
                off += w.numel() * 2
                del w
            check(off == frozen.size, "unpacked bytes")
            for n in f.keys():
                if not n.endswith((".bank", ".step")):
                    small[n] = f.get_tensor(n).to(DEVICE).clone()
        check(sum(x.numel() * x.element_size() for x in small.values()) == 9787680, "small weights")
        path.close()
        print("Loop-60 decoded, quantizing projections", flush=True)
        packed, offsets = pack(runtime(dispatch), frozen, spec)
        write(
            root / "quantized.json", dict(sha256=sha(packed.path), bytes=packed.size, models=SIZES)
        )

        def projection(tag, n):
            dims = src.tensors[n].dims
            z = torch.empty(dims[::-1], device=DEVICE, dtype=torch.bfloat16)
            for i in range(0, dims[1], 4096):
                rows = min(dims[1] - i, 4096)
                if tag == "Ref60":
                    start_byte = starts[n] + i * dims[0] * 2
                    buf = os.pread(frozen.fd, rows * dims[0] * 2, start_byte)
                    raw = torch.from_numpy(np.frombuffer(buf, dtype="<u2").copy()).view(
                        torch.bfloat16
                    )
                else:
                    t = choices[tag][n]
                    stride = byte_count((dims[0], 1), t)
                    buf = os.pread(packed.fd, rows * stride, offsets[n, t] + i * stride)
                    raw = torch.from_numpy(unpack(buf, t)).bfloat16()
                z[i : i + rows].copy_(raw.reshape(rows, dims[0]))
            return z

        config = hf.Qwen3_5TextConfig(**json.loads((HERE / "text-config.json").read_bytes()))
        config._attn_implementation = "sdpa"
        with torch.device("meta"):
            model = (
                Student(hf.Qwen3_5TextModel(config), None).bfloat16().eval().requires_grad_(False)
            )
        rot = rotary(hf, config, DEVICE)
        groups = []
        labels = []
        order = []
        for lo, hi in [(0, 128), (128, 256), (256, 384)]:
            batch = [r for r in panels if lo < len(r["tokens"]) <= hi]
            if not batch:
                continue
            n = max(len(r["tokens"]) for r in batch) - 1
            ids = torch.zeros(len(batch), n, dtype=torch.long, device=DEVICE)
            valid = torch.zeros_like(ids, dtype=torch.bool)
            for i, r in enumerate(batch):
                tokens = r["tokens"]
                ids[i, : len(tokens) - 1] = torch.tensor(tokens[:-1], device=DEVICE)
                valid[i, : len(tokens) - 1] = True
                labels.extend(tokens[j + 1] for j in r["positions"])
                order.append(r)
            pos = torch.arange(n, device=DEVICE)
            mask = (pos[:, None] >= pos)[None, None] & valid[:, None, None, :]
            groups.append(dict(ids=ids, valid=valid, mask=mask, pos=pos, batch=batch, h={}))
        check(len(labels) == 1124 and len(order) == 30, "transfer count")
        tables = {k: projection(k, "token_embd.weight") for k in ("Ref60", "flat4", "release")}

        def vocab(k):
            return tables[k if k in tables else "release"]

        for item in groups:
            item["h"] = {tag: F.embedding(item["ids"], vocab(tag)) for tag in SIZES}
        for g in range(8):
            c = model.cells[g]
            layer = model.attention[g]
            for k in c.state_dict():
                if k.startswith("projections."):
                    continue
                key = f"layers.{2 * g}." + ("input_mix" if k == "mix" else k)
                install(c, k, small[key])
            for k in layer.state_dict():
                if k.removesuffix(".weight") in ATTN:
                    continue
                install(layer, k, small[f"layers.{2 * g + 1}." + k])
            cache = {}
            for tag in SIZES:

                def get(n, tag=tag, cache=cache):
                    sig = n, choices[tag][n] if tag != "Ref60" else 0
                    if sig not in cache:
                        cache[sig] = projection(tag, n)
                    return cache[sig]

                weights = {
                    (k, d): get(f"blk.{4 * g + d}.{f}.weight")
                    for k, f in GDN.items()
                    for d in range(3)
                }
                for k, f in ATTN.items():
                    install(layer, k + ".weight", get(f"blk.{4 * g + 3}.{f}.weight"))

                def project(key, inp, *, d, skipped, weights=weights):
                    check(not skipped, "unexpected skip")
                    return F.linear(inp, weights[key, d])

                c.project = project
                for item in groups:
                    h = item["h"][tag]
                    x = h
                    state = blocks.State()
                    rope = rot(h, item["pos"][None, None].expand(3, len(h), -1))
                    for d in range(3):
                        if d:
                            h = torch.lerp(h, x, c.mix[d - 1].to(h.dtype).tanh())
                        h = c.visit(h, d, state, item["valid"], False, blocks.gdn_forward)[0]
                    y = blocks.block_forward(layer, h, state, item["valid"], item["mask"], rope)
                    check(bool(torch.isfinite(y).all()), "invalid hidden state")
                    item["h"][tag] = y
                del c.project, weights, project, get
            del cache
            c.to("meta")
            layer.to("meta")
            print(now(), "loop group", g, flush=True)
        scores = {}
        target = torch.tensor(labels, device=DEVICE)
        for tag in SIZES:
            selected = [
                item["h"][tag][i, r["positions"]]
                for item in groups
                for i, r in enumerate(item["batch"])
            ]
            h = torch.cat(selected)
            h = (
                (1 + small["norm.weight"].float()) * F.rms_norm(h.float(), (2560,), eps=1e-6)
            ).bfloat16()
            lp = F.linear(h, vocab(tag)).float().log_softmax(-1)
            pred = lp.argmax(-1)
            if tag == "Ref60":
                ref = lp
                base = pred
            kl = (ref.exp() * (ref - lp)).sum(-1)
            ce = -lp[torch.arange(len(target), device=DEVICE), target]
            check(
                bool(torch.isfinite(ce).all() and torch.isfinite(kl).all() and kl.min() > -0.0001),
                "invalid loop score",
            )
            rows = []
            offset = 0
            for r in order:
                n = len(r["positions"])
                j = slice(offset, offset + n)
                keep = target[j] != 248046
                rows.append(
                    dict(
                        uid=r["id"],
                        task=r["domain"],
                        n=n,
                        kl=float(kl[j].mean()),
                        content_kl=float(kl[j][keep].mean()) if keep.any() else None,
                        ce=float(ce[j].mean()),
                        prior_ce=r["prior_ce"],
                        match=float((pred[j] == base[j]).float().mean()),
                        correct=float((pred[j] == target[j]).float().mean()),
                    )
                )
                offset += n
            scores[tag] = rows
            if tag == "Ref60":
                delta = mean(abs(r["ce"] - r["prior_ce"]) for r in rows)
                print("reference vs replay mean absolute CE difference", delta, flush=True)
                check(delta < 0.25, "Ref60 replay mismatch")
            aggregate = {
                tag + "/" + k: mean(r[k] for r in rows if r[k] is not None)
                for k in ("kl", "ce", "match", "correct", "content_kl")
            }
            exp.log_metrics(aggregate, step=len(rows))
            print(tag, aggregate, flush=True)
        write(root / "results.json", dict(payload=SIZES, rows=scores))
        exp.log_metric("probe_complete", 1, step=30)
        packed.close()
        frozen.close()
    finally:
        exp.end()
    seal(root)
    print("verified", name, flush=True)
