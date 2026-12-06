"""Stage filtered official HotpotQA distractor data for an offline worker."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve

import pyarrow.parquet as pq

REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
URL = f"https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/{REVISION}/distractor"
SPLITS = (
    ("train", "train-00000-of-00002.parquet", 9000),
    ("dev", "validation-00000-of-00001.parquet", 3500),
)


def stage(root, split, name, limit):
    source = root / name
    if not source.exists():
        temp = source.with_suffix(".tmp")
        urlretrieve(f"{URL}/{name}", temp)
        temp.replace(source)
    rows = []
    batches = pq.ParquetFile(source).iter_batches(
        batch_size=512, columns=["context", "supporting_facts", "question"]
    )
    for batch in batches:
        for row in batch.to_pylist():
            context = row["context"]
            support = row["supporting_facts"]
            sentences = list(zip(context["title"], context["sentences"], strict=True))
            labels = set(zip(support["title"], support["sent_id"], strict=True))
            available = {(title, i) for title, lines in sentences for i in range(len(lines))}
            if len(labels) != 2 or not labels <= available or not 2 <= len(available) <= 64:
                continue
            rows.append(
                {
                    "context": sentences,
                    "supporting_facts": sorted(labels),
                    "question": row["question"],
                }
            )
            if len(rows) == limit:
                break
        if len(rows) == limit:
            break
    (root / f"hotpot-{split}.json").write_text(
        json.dumps(rows, ensure_ascii=False), encoding="utf-8"
    )
    print(split, len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor() as pool:
        futures = [pool.submit(stage, args.root, *split) for split in SPLITS]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
