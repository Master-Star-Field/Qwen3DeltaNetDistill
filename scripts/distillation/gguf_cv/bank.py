"""Recreate official tensors from the paired BF16 release. Never requantize Q4/Q6 input."""

import argparse
import math
import os
import shutil
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from layout import BF16, F32, GGUF, Q4, Q6, TYPE, byte_count, check, piece_name, plan
from native import Engine
from tracking import HERE, PROTOCOL, monitor, now, seal, sha, start, write


def expanded(blob):
    # Reconstruct the high 16 bits of IEEE binary32 exactly.
    return (np.frombuffer(blob, dtype="<u2").astype("<u4") << 16).view("<f4")


def compare(q, b, qt, bt, engine, fp, fb, directory, alternate):
    check(qt.dims == bt.dims and qt.name == bt.name, "changed shape")
    fp.seek(q.start + qt.offset)
    fb.seek(b.start + bt.offset)
    record = dict(
        name=qt.name,
        family=qt.family,
        layer=qt.layer,
        kind=TYPE[qt.kind],
        bytes=qt.size,
        params=math.prod(qt.dims),
    )
    if qt.kind == F32:
        check(bt.kind == F32 and qt.size == bt.size, "inconsistent F32")
        return dict(**record, exact=fp.read(qt.size) == fb.read(bt.size))
    check(qt.kind in (Q4, Q6) and bt.kind == BF16 and len(qt.dims) == 2, "not quantized matrix")
    cols, nrows = qt.dims
    part = max(1, (2**21) // cols)
    alt = Q6 if qt.kind == Q4 else Q4
    target = directory / piece_name(qt, alt)
    signal, error, other, delta = 0.0, 0.0, 0.0, 0.0
    identical, blocks = 0, 0
    worst = 0.0
    with target.open("xb") if alternate else nullcontext() as out:
        for i in range(0, nrows, part):
            n = min(part, nrows - i)
            x = expanded(fb.read(n * cols * 2)).reshape(n, cols)
            check(np.isfinite(x).all(), "non-finite weight")
            original = fp.read(byte_count(x.shape[::-1], qt.kind))
            z = engine.decode(original, qt.kind).reshape(x.shape)
            expected = engine.quant(x, qt.kind)
            width = 144 if qt.kind == Q4 else 210
            same = (np.frombuffer(original, dtype=np.uint8) == expected).reshape(-1, width).all(1)
            blocks += len(same)
            identical += int(same.sum())
            if not same.all():
                replay = engine.decode(expected, qt.kind).reshape(x.shape)
                delta += np.sum((replay - z) ** 2, dtype=np.float64)
            v = (x * x).sum(1, dtype=np.float64)
            e = ((x - z) ** 2).sum(1, dtype=np.float64)
            worst = max(worst, float(np.sqrt((e / np.maximum(v, 1e-30)).max())))
            signal += v.sum()
            error += e.sum()
            if alternate:
                replacement = engine.quant(x, alt)
                out.write(replacement)
                y = engine.decode(replacement, alt)
                other += np.sum((y - x.ravel()) ** 2, dtype=np.float64)
    check(signal > 0, "zero signal")
    record.update(
        signal=signal,
        squared_error=error,
        rel_rmse=math.sqrt(error / signal),
        worst_row=worst,
        blocks=blocks,
        identical_blocks=identical,
        exact=identical == blocks,
        replay_rel_rmse=math.sqrt(delta / signal),
    )
    if alternate:
        check(target.stat().st_size == byte_count(qt.dims, alt), "bank size")
        record.update(
            alternate=TYPE[alt],
            alternate_sha256=sha(target),
            file=target.name,
            alternate_rel_rmse=math.sqrt(other / signal),
            alternate_squared_error=other,
        )
    return record


def build(data, name):
    check(not (data / name).exists() and not (data / "bank").exists(), "duplicate bank")
    q = GGUF(data / "OCC-4B-Q4_K_M.gguf")
    b = GGUF(data / "OCC-4B-BF16.gguf")
    check(
        sha(q.path) == PROTOCOL["sha256"]["Q4_K_M"] and sha(b.path) == PROTOCOL["sha256"]["BF16"],
        "LFS hash",
    )
    check(q.tensors.keys() == b.tensors.keys(), "mismatched GGUF releases")
    check(shutil.disk_usage(data).free > 10 * 2**30, "storage")
    engine = Engine(data / "llama")
    plans = [plan(q, k)[0] for k in PROTOCOL["variants"] if k != "teacher"]
    needs = {key for scheme in plans for key, t in scheme.items() if q.tensors[key].kind != t}
    root = data / name
    directory = data / "bank"
    directory.mkdir()
    root.mkdir()
    for path in [*HERE.glob("*.py"), HERE / "cpu.cpp", HERE / "protocol.json"]:
        shutil.copyfile(path, root / path.name)
    params = dict(
        variant="tensor_replay",
        tensors=len(q.tensors),
        training_steps=0,
        device="cpu",
        engine=PROTOCOL["cpu_engine"],
        revision=PROTOCOL["revision"],
        planned_alternates=len(needs),
        protocol=sha(HERE / "protocol.json"),
    )
    exp = start(root, name, params)
    try:
        table = []
        with q.path.open("rb") as fp, b.path.open("rb") as fb:
            for i, qt in enumerate(q.tensors.values(), 1):
                row = compare(
                    q, b, qt, b.tensors[qt.name], engine, fp, fb, directory, qt.name in needs
                )
                table.append(row)
                if i % 50 == 0 or i == len(q.tensors):
                    blocks = sum(v.get("blocks", 0) for v in table)
                    stats = dict(
                        replay_block_match_pct=100
                        * sum(v.get("identical_blocks", 0) for v in table)
                        / blocks,
                        exact_tensors=sum(r["exact"] for r in table),
                        processed_tensors=i,
                    )
                    exp.log_metrics(stats, step=i)
                    monitor("progress", name, i)
                    print(now(), i, stats, flush=True)
        for t in (Q4, Q6):
            sub = [r for r in table if r["kind"] == TYPE[t] and r["layer"] != 32]
            err = sum(v["squared_error"] for v in sub)
            signal = sum(v["signal"] for v in sub)
            exp.log_metric(
                "weight_rel_rmse_pct/" + TYPE[t], 100 * math.sqrt(err / signal), step=len(table)
            )
        hashes = {r["file"]: r["alternate_sha256"] for r in table if "file" in r}
        check(
            len(hashes) == len(needs) and all(sha(directory / k) == v for k, v in hashes.items()),
            "incomplete bank",
        )
        write(root / "bank.json", hashes)
        write(
            root / "results.json",
            dict(Q4_K_M=q.describe(), BF16=b.describe(), stats=stats, tensors=table),
        )
        exp.log_metric("probe_complete", 1, step=len(table))
    except Exception:
        monitor("status", name, "failed")
        raise
    finally:
        exp.end()
    seal(root)
    monitor("status", name, "completed")
    print("verified", name, flush=True)


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--data", type=Path, required=True)
    a = parser.parse_args()
    build(a.data.resolve(strict=True), a.name)
