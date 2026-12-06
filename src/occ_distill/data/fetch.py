"""Download the pinned teacher and bounded source pools without GPU dependencies."""

import json
import time
import hashlib
from concurrent.futures import ThreadPoolExecutor

import httpx

from huggingface_hub import get_token, snapshot_download

from occ_distill.runtime.paths import ROOT, CONFIG_ROOT

LOCK = json.loads((CONFIG_ROOT / "sources.lock.json").read_text())
PROTOCOL = json.loads((CONFIG_ROOT / "training.json").read_text())


def json_lines(response):
    # Split bytes on LF. Unicode paragraph separators can legally occur inside JSON strings.
    pending = b""

    for chunk in response.iter_bytes():
        pending += chunk
        lines = pending.split(b"\n")
        pending = lines.pop()
        yield from lines

    if pending.strip():
        yield pending


def fetch_source(item):
    repo, split = item["dataset"], item["split"]
    revision = LOCK["datasets"][repo]["revision"]
    name = f"{repo.split('/')[-1]}--{split}"
    target = ROOT / "data/raw" / f"{name}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists():
        return

    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/data/{split}.jsonl"
    headers = {"Authorization": f"Bearer {get_token()}"} if get_token() else {}

    for attempt in range(5):
        try:
            count = 0
            digest = hashlib.sha256()

            with httpx.stream(
                "GET", url, headers=headers, follow_redirects=True, timeout=120
            ) as response:
                response.raise_for_status()

                with target.with_suffix(".partial").open("wb") as stream:
                    for line in json_lines(response):
                        if not line.strip():
                            continue

                        json.loads(line)
                        payload = line + b"\n"
                        stream.write(payload)
                        digest.update(payload)
                        count += 1

                        if count % 5000 == 0:
                            print(name, count, flush=True)

                        if count == 50000:
                            break

            target.with_suffix(".partial").replace(target)
            manifest = {
                "dataset": repo,
                "split": split,
                "revision": revision,
                "rows": count,
                "sha256": digest.hexdigest(),
            }
            target.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
            print("READY", name, count, flush=True)

            return
        except Exception as error:
            print(name, "retry", attempt, type(error).__name__, flush=True)

            if attempt == 4:
                raise

            time.sleep(2**attempt)


def fetch_model():
    revision = LOCK["models"]["occ-ai/OCC-4B"]["revision"]
    path = snapshot_download(
        "occ-ai/OCC-4B",
        revision=revision,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"],
    )
    (ROOT / "runs/model-path.txt").write_text(path)
    print("READY teacher", flush=True)


def main():
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(fetch_model)] + [
            pool.submit(fetch_source, item) for item in PROTOCOL["training"]["mixture"]
        ]

        for future in futures:
            future.result()

    (ROOT / "runs/fetch.complete").touch()


if __name__ == "__main__":
    main()
