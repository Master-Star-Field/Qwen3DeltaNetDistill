"""Materialise only the required spans from public, pinned files. Nothing executes remotely."""

import argparse
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

LOCK = Path(__file__).resolve().parents[3] / "configs/distillation/candidate_b_downloads.json"
SPAN_LOCK = LOCK.with_name("candidate_b_spans.json")
MIB = 1024 * 1024


def write_json(p, data):
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", "utf8")
    os.replace(tmp, p)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(MIB), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_local(root, pins=None):
    """Offline verification of every consumed byte range and materialized Parquet."""
    if pins is None:
        pins = json.loads(SPAN_LOCK.read_bytes())
    for name, expected in {**pins["spans"], **pins["derived"]}.items():
        f = root / name
        if f.is_symlink() or not f.is_file() or sha(f) != expected:
            raise ValueError(f"missing or changed candidate B input {name}")


def fetch(spec, offset, last, path):
    # Distinct local names for spans. Never persist a signed redirect URL.
    url = (
        f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{spec['path']}"
    )
    expected = json.loads(SPAN_LOCK.read_bytes())["spans"].get(path.name)
    if expected is None:
        # Whole BM25 shards are pinned in the archived evaluation panel.
        if offset != 0 or last != spec["size"] or not spec.get("sha256"):
            raise ValueError("missing SHA256 for the requested byte range")
        expected = spec["sha256"]
    length = last - offset
    if not 0 <= offset < last <= spec["size"]:
        raise ValueError("invalid span")
    info = path.with_suffix(path.suffix + ".receipt.json")
    src = {**spec, "span": [offset, last]}
    if path.is_file() and info.is_file():
        saved = json.loads(info.read_bytes())
        if (
            saved["request"] == src
            and path.stat().st_size == length
            and sha(path) == saved["received_sha256"] == expected
        ):
            return
        raise ValueError(f"corrupt or mismatched cached span {path.name}")
    if shutil.disk_usage(path.parent).free < length + 12 * 1024**3:
        raise OSError("Less than 12 GiB would remain")
    tmp = path.with_suffix(path.suffix + ".partial")
    start = offset + (tmp.stat().st_size if tmp.exists() else 0)
    while start < last:
        stop = min(last, start + 32 * MIB) - 1
        for attempt in range(5):
            try:
                headers = {"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"}
                with requests.get(url, stream=True, timeout=(12, 70), headers=headers) as r:
                    if (
                        r.status_code != 206
                        or r.headers.get("Content-Range") != f"bytes {start}-{stop}/{spec['size']}"
                    ):
                        raise OSError(
                            f"{path.name} unexpected response {r.status_code} or Content-Range"
                        )
                    block = r.content
                if len(block) != stop - start + 1:
                    raise OSError("short read")
                break
            except (requests.RequestException, OSError) as exc:
                if attempt == 4:
                    raise OSError(f"{path.name} failed at {start} ({type(exc).__name__})") from None
                time.sleep(2**attempt)
        with tmp.open("ab") as sink:
            sink.write(block)
        start = stop + 1
    code = sha(tmp)
    if (
        tmp.stat().st_size != length
        or code != expected
        or (length == spec["size"] and spec["sha256"] and spec["sha256"] != code)
    ):
        raise ValueError(f"{path.name} digest or length")
    os.replace(tmp, path)
    write_json(info, {"request": src, "received_sha256": code})
    print(f"OK {path.name} {length:,} bytes {code[:12]}", flush=True)


def collect(root, key, spec):
    if spec["read"] is not None:
        return fetch(spec, 0, spec["read"], root / (key + Path(spec["path"]).suffix))
    # Arrow only needs the footer and the selected row groups. Build a small
    # contiguous prefix, then construct the subset from the original metadata.
    import pyarrow.parquet as pq

    end = spec["size"]
    fn = root / (key + ".tail")
    fetch(spec, end - min(2 * MIB, end), end, fn)
    with fn.open("rb") as tail:
        tail.seek(-8, 2)
        required = int.from_bytes(tail.read(4), "little") + 8
    if required > 32 * MIB or required > end:
        raise ValueError(f"unreasonable parquet metadata for {key}")
    if required > fn.stat().st_size:
        fn = root / (key + ".footer")
        fetch(spec, end - required, end, fn)
    meta = pq.read_metadata(fn)
    needed = {"cosmo": 7500, "fm": 11000, "nm4": 8500, "nm4_more": 8500, "fw": 27000}[key]
    groups, rows, bound = [], 0, 0
    for i in range(meta.num_row_groups):
        rg = meta.row_group(i)
        groups.append(i)
        rows += rg.num_rows
        for j in range(rg.num_columns):
            col = rg.column(j)
            start = col.dictionary_page_offset or col.data_page_offset
            bound = max(bound, start + col.total_compressed_size)
        if rows >= needed:
            break
    if bound > 600 * MIB:
        raise ValueError(f"{key} requested row groups span {bound} bytes")
    head = root / (key + ".head")
    fetch(spec, 0, bound, head)
    dst = root / (key + ".parquet")
    tmp = dst.with_suffix(".work")
    pf = pq.ParquetFile(head, metadata=meta)
    with pq.ParquetWriter(tmp, pf.schema_arrow, compression="zstd") as w:
        for batch in pf.iter_batches(batch_size=384, row_groups=groups):
            w.write_batch(batch)
    if pq.read_metadata(tmp).num_rows != rows:
        raise ValueError("wrong row count")
    if sha(tmp) != json.loads(SPAN_LOCK.read_bytes())["derived"][dst.name]:
        raise ValueError("unexpected derived data, check PyArrow version")
    os.replace(tmp, dst)
    write_json(
        dst.with_suffix(".rows.json"), {"groups": groups, "rows": rows, "derived_sha256": sha(dst)}
    )
    print(f"OK {key} materialized {rows:,} rows", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        if args.only:
            ap.error("--verify-only checks all sources")
        verify_local(args.output)
        print("Verified pinned public inputs")
        return
    args.output.mkdir(parents=True, exist_ok=True)
    entries = json.loads(LOCK.read_bytes())
    failures = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {k: pool.submit(collect, args.output, k, entries[k]) for k in args.only or entries}
        for k, job in jobs.items():
            try:
                job.result()
            except Exception as e:
                print("ERROR", k, str(e)[:160], flush=True)
                failures.append(k)
    if failures:
        raise RuntimeError(f"missing pinned sources: {failures}")


if __name__ == "__main__":
    main()
