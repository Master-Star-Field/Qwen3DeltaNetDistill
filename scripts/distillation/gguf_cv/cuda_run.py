"""One dedicated Cryri allocation. Serial inference on a predeclared backend."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import struct
import subprocess as sp
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from layout import GGUF, byte_count, check, header, plan
from run import distance, metrics, positions, summarize
from tracking import HERE, PROTOCOL, now, seal, sha, start, write

P = pathlib.Path
DEVICE = os.environ.get("CV_DEVICE", "cpu")
check(DEVICE in ("cpu", "cuda"), "explicit backend")
ARMS = {
    2: "teacher",
    5: "release",
    6: "embed4",
    7: "down4",
    8: "qkv4",
    9: "v4",
    10: "flat4",
    11: "flip",
    12: "boost_qkv",
    13: "boost_down",
    14: "boost_out",
    15: "boost_gate",
    18: "text",
}
URL = "https://huggingface.co/occ-ai/OCC-4B-GGUF/resolve/" + PROTOCOL["revision"] + "/"
FILES = {"BF16": 8665619552, "Q4_K_M": 2783446112}
PANEL = "3cab78029a8ab0d625c5507bb0d03ea3af8cd5c896fa37f94ea1bd35cc3308ce"


class Memory:
    def __init__(self, name, nbytes):
        self.fd = os.memfd_create(name)
        self.path = P("/proc/self/fd") / str(self.fd)
        self.size = nbytes
        os.ftruncate(self.fd, nbytes)

    def close(self):
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def put(self, start, buf):
        check(start >= 0 and start + len(buf) <= self.size, "RAM buffer range")
        check(os.pwrite(self.fd, buf, start) == len(buf), "short write")

    def copy(self, other, src, dst, n):
        for i in range(0, n, 8 << 20):
            count = min(n - i, 8 << 20)
            raw = os.pread(other.fd, count, src + i)
            check(len(raw) == count, "short read")
            self.put(dst + i, raw)


def download(name, url, size, digest):
    mem = Memory(name, size)
    unit = 32 << 20

    def piece(start):
        end = min(start + unit, size)
        for i in range(5):
            try:
                req = urllib.request.Request(
                    url,
                    headers={"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"},
                )
                with urllib.request.urlopen(req, timeout=80) as r:
                    check(
                        r.status == 206
                        and r.headers["Content-Range"] == f"bytes {start}-{end - 1}/{size}",
                        "range",
                    )
                    buf = r.read(unit + 1)
                    check(len(buf) == end - start, "size")
                    mem.put(start, buf)
                    return len(buf)
            except Exception as e:
                print(
                    now(),
                    "download retry",
                    name,
                    start,
                    type(e).__name__,
                    getattr(e, "code", None),
                    flush=True,
                )
                time.sleep(2**i)
        raise RuntimeError("incomplete pinned download")

    with ThreadPoolExecutor(5) as pool:
        received = 0
        for i, n in enumerate(pool.map(piece, range(0, size, unit))):
            received += n
            if i % 20 == 0:
                print(now(), "staged", name, received, size, flush=True)
    check(sha(mem.path) == digest, "LFS mismatch")
    return mem


def runtime(dispatch):
    lib = dispatch / "cuda12"
    noble = lib / "noble"
    paths = [str(lib)] + [
        str(noble / n / "usr/lib/x86_64-linux-gnu")
        for n in ("libc6", "libstdc++6", "libgcc-s1", "libgomp1")
    ]
    cuda = dispatch.parent / "artifacts/tri6_lag/venv/lib/python3.12/site-packages/nvidia"
    paths.extend(str(cuda / n / "lib") for n in ("cuda_runtime", "cublas"))
    paths += ["/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu"]
    exe = dispatch / "build2/scorer"
    check(
        sha(exe) == "cba6176b50fd9daa1db1a2b7de304cbe2b88da9dc6831ca415432fda3727a7d3",
        "executable identity",
    )
    return [
        str(P(paths[1]) / "ld-linux-x86-64.so.2"),
        "--library-path",
        ":".join(paths),
        str(exe),
        str(dispatch / "build2/backends"),
    ]


def pack(cmd, src, spec):
    dest = Memory("alternate", sum(byte_count(dims, t) for _, dims, t in spec.values()))
    lines = []
    offsets = {}
    offset = 0
    for name, (pos, (cols, rows), k) in spec.items():
        lines.append(f"{pos} {offset} {rows} {cols} {k}\n")
        offsets[name] = offset
        offset += byte_count((cols, rows), k)
    p = sp.run(
        cmd + ["--bank", str(src.fd), str(dest.fd)],
        input="".join(lines).encode(),
        stdout=sp.PIPE,
        pass_fds=(src.fd, dest.fd),
        check=True,
        timeout=1200,
    )
    check(p.stdout.strip() == f"encoded {offset}".encode(), "bank conversion")
    return dest, offsets


def make_bank(cmd, src, bf, mem):
    variants = {v for v in ARMS.values() if v != "teacher"}
    spec = {}
    for variant in sorted(variants):
        chosen, _ = plan(src, variant)
        for key, t in chosen.items():
            qt = src.tensors[key]
            bt = bf.tensors[key]
            if t != qt.kind:
                check(bt.kind == 30 and bt.dims == qt.dims, "unaligned source")
                spec[key] = (bf.start + bt.offset, bt.dims, t)
    check(len(spec) == 101, "incomplete interventions")
    alt, offsets = pack(cmd, mem, spec)
    hashes = {}
    for key, offset in offsets.items():
        _, dims, kind = spec[key]
        size = byte_count(dims, kind)
        h = hashlib.sha256()
        for i in range(0, size, 8 << 20):
            h.update(os.pread(alt.fd, min(8 << 20, size - i), offset + i))
        hashes[key] = h.hexdigest()
    return alt, offsets, hashes


def retain_selected(variant, src, alt, offsets, hashes, local, out, read_at=None):
    """Keep only selected replacements that differ from the previously verified local bank."""
    check(variant in {ARMS[i] for i in range(12, 16)}, "not an eligible allocation")
    check(set(local) == set(hashes) == set(offsets), "alternate manifest")
    chosen, _ = plan(src, variant)
    if read_at is None:
        read_at = os.pread
    kept = {}
    for key, t in chosen.items():
        original = src.tensors[key]
        if t == original.kind or hashes[key] == local[key]:
            continue
        check(P(key).name == key and key.startswith("blk.") and t == 14, "alternate target")
        n = byte_count(original.dims, t)
        path = out / (key + ".Q6_K.bin")
        check(path.parent == out and not path.is_symlink(), "invalid retention path")
        with path.open("xb") as target:
            for start in range(0, n, 4 << 20):
                length = min(n - start, 4 << 20)
                chunk = read_at(alt.fd, length, offsets[key] + start)
                check(len(chunk) == length and target.write(chunk) == length, "short alternate")
        check(sha(path) == hashes[key], "retained tensor checksum")
        kept[key] = dict(file=path.name, bytes=n, sha256=hashes[key])
    write(out / "selection-assets.json", dict(variant=variant, tensors=kept))
    return kept


def build(variant, source, src, alt, offsets):
    chosen, amount = plan(src, variant)
    hdr = header(src, chosen)
    result = Memory(variant, len(hdr) + amount)
    result.put(0, hdr)
    pos = len(hdr)
    for name, k in chosen.items():
        t = src.tensors[name]
        count = byte_count(t.dims, k)
        check(count % 32 == 0, "unaligned tensor")
        if k == t.kind:
            result.copy(source, src.start + t.offset, pos, count)
        else:
            result.copy(alt, offsets[name], pos, count)
        pos += count
    obj = GGUF(result.path)
    check(
        pos == result.size
        and obj.payload == amount
        and {key: t.kind for key, t in obj.tensors.items()} == chosen,
        "allocation",
    )
    return result


class Score:
    def __init__(self, cmd, dispatch, mem):
        plugin = dispatch / "cuda12/libggml-cuda.so" if DEVICE == "cuda" else "--cpu-only"
        self.proc = sp.Popen(
            cmd + [str(plugin), str(mem.path)], stdin=sp.PIPE, stdout=sp.PIPE, pass_fds=(mem.fd,)
        )
        header = self.proc.stdout.readline().decode().strip().split()
        check(len(header) == 4 and header[:2] == ["READY", "248320"], "model failed to load")
        self.used = int(header[3])
        check((self.used > 0) == (DEVICE == "cuda"), "backend mismatch")
        self.mtp = int(header[2])

    def logits(self, ids):
        n = len(ids)
        self.proc.stdin.write(struct.pack("<i", n) + np.asarray(ids, dtype="<i4").tobytes())
        self.proc.stdin.flush()
        out = np.frombuffer(self.proc.stdout.read(4 * 4 * 248320), dtype="<f4").reshape(4, 248320)
        check(np.isfinite(out).all(), "invalid logits")
        return out

    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
        check(self.proc.wait(timeout=45) == 0, "engine failure")


def run_one(cmd, dispatch, out, num, variant, scope, model, panel, teacher, release, expected=None):
    info = GGUF(model.path)
    sig = sha(model.path)
    if expected:
        check(sig == expected, "confirmation checksum")
    name = f"annenkov_cv_{num}"
    os.environ["OCC_DISTILL_RUN_NAME"] = name
    root = out / name
    check(root.resolve() == root and not root.exists(), "result conflict")
    root.mkdir(mode=0o700)
    scorer = Score(cmd, dispatch, model)
    params = dict(
        variant=variant,
        recipe=PROTOCOL["variants"][variant],
        scope=",".join(scope),
        model_sha256=sig,
        file_bytes=model.size,
        tensor_bytes=info.payload,
        device=DEVICE,
        training_steps=0,
        n_layers=32,
        mtp_layers=scorer.mtp,
        use_mtp=False,
        engine=PROTOCOL["cpu_engine"],
        n_gpu_layers=100 if DEVICE == "cuda" else 0,
        n_threads=4 if DEVICE == "cuda" else 14,
        device_allocation_bytes=scorer.used,
        context=512,
        panel_sha256=PANEL,
        protocol=sha(HERE / "protocol.json"),
        positions_per_prompt=4,
        questions=sum(len(panel[k]) for k in scope),
    )
    if DEVICE == "cuda":
        execution = json.loads((HERE / "execution.json").read_bytes())
        check(
            execution["base_protocol"] == params["protocol"]
            and all(
                execution[k] == params[k]
                for k in ("engine", "n_gpu_layers", "n_threads", "use_mtp", "device")
            ),
            "server placement plan",
        )
        params["execution_sha256"] = sha(HERE / "execution.json")
    if variant in ("release", "teacher"):
        check(
            sig == PROTOCOL["sha256"]["BF16" if variant == "teacher" else "Q4_K_M"],
            "reference drift",
        )
    exp = start(root, name, params, local=False)
    step = 0
    results = {}
    try:
        for split in scope:
            rows = []
            with (root / f"{split}.jsonl").open("x") as fp:
                for i, item in enumerate(panel[split], 1):
                    uid = item["uid"]
                    step += 1
                    x = scorer.logits(item["tokens"])
                    if variant == "teacher":
                        teacher[uid] = x
                    elif variant == "release" and split == "screen":
                        release[uid] = x
                    t = teacher[uid]
                    row = dict(
                        uid=uid,
                        task=item["task"],
                        split=split,
                        step=step,
                        tokens=len(item["tokens"]),
                        positions=positions(len(item["tokens"])),
                        teacher=metrics(t, item)["pred"],
                        **metrics(x, item),
                        **distance(t, x),
                    )
                    if variant == "text":
                        diff = np.abs(x - release[uid])
                        row.update(
                            exact=bool(np.array_equal(x, release[uid])),
                            max_abs_diff=float(diff.max()),
                        )
                    fp.write(json.dumps(row, allow_nan=False) + "\n")
                    fp.flush()
                    rows.append(row)
                    if i % 24 == 0 or i == len(panel[split]):
                        scores = summarize(rows)
                        exp.log_metrics({split + "/" + k: v for k, v in scores.items()}, step=step)
                        exp.log_metric("evaluated_questions", step, step=step)
                        if i % 96 == 0:
                            print(now(), name, split, i, scores, flush=True)
            results[split] = dict(
                overall=scores,
                by_task={
                    k: summarize([r for r in rows if r["task"] == k])
                    for k in sorted({r["task"] for r in rows})
                },
            )
        check(step == params["questions"], "budget")
        write(root / "results.json", results)
        exp.log_metric("tensor_bytes", info.payload, step=step)
        exp.log_metric("probe_complete", 1, step=step)
    finally:
        exp.end()
        scorer.close()
    seal(root)
    print(now(), "verified", name, flush=True)
    return results, sig


def main(dispatch, out):
    cmd = runtime(dispatch)
    check(sha(HERE / "panel.json") == PANEL, "panel hash")
    panel = json.loads((HERE / "panel.json").read_bytes())
    check(len(panel["screen"]) == 96 and len(panel["holdout"]) == 288, "protocol size")
    key = "BF16"
    b = download(key, URL + "OCC-4B-BF16.gguf", FILES[key], PROTOCOL["sha256"][key])
    teacher = {}
    release = {}
    both = ["screen", "holdout"]
    run_one(cmd, dispatch, out, 2, "teacher", both, b, panel, teacher, release)
    key = "Q4_K_M"
    q = download(key, URL + "OCC-4B-Q4_K_M.gguf", FILES[key], PROTOCOL["sha256"][key])
    src = GGUF(q.path)
    run_one(cmd, dispatch, out, 5, "release", both, q, panel, teacher, release)
    alt, offsets, hashes = make_bank(cmd, src, GGUF(b.path), b)
    b.close()
    write(out / "bank-sha256.json", hashes)
    scores = {}
    for i in [18, *range(6, 16)]:
        variant = ARMS[i]
        m = build(variant, q, src, alt, offsets)
        scope = both if i < 12 else ["screen"]
        result, sig = run_one(cmd, dispatch, out, i, variant, scope, m, panel, teacher, release)
        if i in (12, 13, 14, 15):
            scores[variant] = {"sha256": sig, "screen_kl": result["screen"]["overall"]["kl"]}
        m.close()
    winner = min(scores, key=lambda v: scores[v]["screen_kl"])
    write(out / "selection.json", dict(utc=now(), screen=scores, variant=winner))
    m = build(winner, q, src, alt, offsets)
    run_one(
        cmd,
        dispatch,
        out,
        17,
        winner,
        ["holdout"],
        m,
        panel,
        teacher,
        release,
        scores[winner]["sha256"],
    )
    m.close()
    q.close()
    local_bank = HERE / "local-bank.json"
    if local_bank.is_file():
        retain_selected(winner, src, alt, offsets, hashes, json.loads(local_bank.read_bytes()), out)
    alt.close()
    write(out / "GGUF_COMPLETE", dict(utc=now(), runs=sorted([*ARMS, 17])))
    print("GGUF_COMPLETE", flush=True)
    teacher.clear()
    release.clear()
    from loop60 import run as loop_transfer

    loop_transfer(dispatch, out, src)
    write(out / "SUITE_COMPLETE", dict(utc=now(), runs=sorted([*ARMS, 16, 17])))


if __name__ == "__main__":
    main(P(sys.argv[1]), P(sys.argv[2]))
