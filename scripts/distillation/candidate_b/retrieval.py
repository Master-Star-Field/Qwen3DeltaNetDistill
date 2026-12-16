"""Pin the public BM25 collection for overlap screening and offline worker use."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluation_inputs import MATRIX
from fetch import fetch
from records import DEFAULT

from occ_distill.candidate_b.protocol import read, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT)
    args = p.parse_args()
    path = args.root / "evaluation/assets.json"
    if sha(path) != MATRIX["assets.json"]:
        raise ValueError("unrecognized BM25 release")
    base = read(path)["browsecomp-plus-corpus"]
    local = args.root / "bm25"
    local.mkdir(exist_ok=True, parents=True)

    def get(entry):
        key, meta = entry
        dst = local / Path(key).name
        spec = dict(
            repo=base["repo"].removeprefix("datasets/"),
            revision=base["sha"],
            path=key,
            size=meta["bytes"],
            sha256=meta["sha256"],
        )
        fetch(spec, 0, spec["size"], dst)
        if sha(dst) != meta["sha256"]:
            raise ValueError("bad source shard")

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(get, sorted(base["files"].items())))


if __name__ == "__main__":
    main()
