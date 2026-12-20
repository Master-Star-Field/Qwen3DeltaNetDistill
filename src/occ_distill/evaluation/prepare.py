"""Materialize pinned benchmark inputs and a full-corpus BM25 index."""

import os
import sys
import json
import shutil
import hashlib
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import nltk
import bm25s
import Stemmer

from transformers import AutoTokenizer
from datasets import load_dataset

from occ_distill.runtime.paths import ROOT, CONFIG_ROOT, VENDOR_ROOT
from occ_distill.evaluation.prompts import ruler_prompt

DEST = ROOT / "data/evaluation"
VENDOR = VENDOR_ROOT
LOCK = json.loads((CONFIG_ROOT / "sources.lock.json").read_text())
SUBSETS = json.loads((CONFIG_ROOT / "evaluation_subsets.json").read_text())


def prepare_ruler():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    model = (ROOT / "runs/model-path.txt").read_text().strip()
    tasks = ["niah_multikey_1", "niah_multivalue", "vt", "cwe"]
    tokenizer = AutoTokenizer.from_pretrained(model)

    def generate(pair):
        length, task = pair
        command = [
            sys.executable,
            "prepare.py",
            "--save_dir",
            str(DEST / "ruler" / str(length)),
            "--benchmark",
            "synthetic",
            "--task",
            task,
            "--subset",
            "test",
            "--tokenizer_path",
            model,
            "--tokenizer_type",
            "hf",
            "--max_seq_length",
            str(length),
            "--num_samples",
            "10",
            "--random_seed",
            "2926",
            "--model_template_type",
            "base",
        ]
        result = subprocess.run(
            command,
            cwd=VENDOR / "RULER/scripts/data",
            text=True,
            capture_output=True,
            env={
                **os.environ,
                "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
            },
        )
        log = DEST / f"ruler-{length}-{task}.log"
        log.write_text(result.stdout + result.stderr)

        if result.returncode:
            raise RuntimeError(f"RULER preparation failed: {log}")

        path = DEST / "ruler" / str(length) / task / "test.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == 10
        if any(len(ruler_prompt(tokenizer, row)) > length for row in rows):
            raise ValueError(
                f"RULER {task} exceeds its {length}-token input limit with chat framing."
            )
        print("READY RULER", length, task, flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(
            pool.map(
                generate, [(length, task) for length in [4096, 16384, 32768] for task in tasks]
            )
        )


def prepare_search():
    sys.path.insert(0, str(VENDOR / "BrowseComp-Plus/scripts_build_index"))
    from decrypt_dataset import DEFAULT_CANARY, transform_decrypt

    name = "Tevatron/browsecomp-plus"
    questions = load_dataset(name, revision=LOCK["datasets"][name]["revision"], split="test")
    wanted = set(SUBSETS["browsecomp_plus"]["test_ids"])
    selected = [
        transform_decrypt(row, DEFAULT_CANARY, {"query_id"})
        for row in questions
        if str(row["query_id"]) in wanted
    ]
    assert len(selected) == 40
    (DEST / "browsecomp.json").write_text(json.dumps(selected, ensure_ascii=False))
    corpus = load_dataset(
        "Tevatron/browsecomp-plus-corpus",
        revision=LOCK["datasets"]["Tevatron/browsecomp-plus-corpus"]["revision"],
        split="train",
    )
    corpus = corpus.sort("docid")

    if not (DEST / "browsecomp-corpus/dataset_info.json").exists():
        corpus.save_to_disk(str(DEST / "browsecomp-corpus"))

    index = DEST / "bm25"

    if (index / "params.index.json").exists():
        return

    print("Indexing full corpus", len(corpus), flush=True)
    tokens = bm25s.tokenize(
        list(corpus["text"]),
        stemmer=Stemmer.Stemmer("english"),
        stopwords="english",
        show_progress=True,
    )
    retriever = bm25s.BM25(k1=0.9, b=0.4, method="lucene")
    retriever.index(tokens, show_progress=True)
    retriever.save(str(index))
    (DEST / "search-config.json").write_text(
        json.dumps(
            {
                "documents": len(corpus),
                "k1": 0.9,
                "b": 0.4,
                "token_pattern": r"(?u)\b\w\w+\b",
                "stopwords": "bm25s English",
                "stemmer": "Snowball English",
                "ties": "ascending string document ID",
                "source_revision": LOCK["datasets"]["Tevatron/browsecomp-plus-corpus"]["revision"],
            },
            indent=2,
        )
    )
    print("READY search", flush=True)


def prepare_tiny():
    from lm_eval.tasks import TaskManager, get_task_dict

    manager = TaskManager()
    names = [
        "tinyArc",
        "tinyHellaswag",
        "tinyMMLU",
        "tinyTruthfulQA",
        "tinyWinogrande",
        "tinyGSM8k",
    ]
    configs = []

    for name in names:
        dataset = "tinyBenchmarks/" + ("tinyAI2_arc" if name == "tinyArc" else name)
        config = manager._factory._load_full_config(manager.task_index[name], None)
        config["dataset_kwargs"] = {"revision": LOCK["datasets"][dataset]["revision"]}
        configs.append(config)

    tasks = get_task_dict(configs, task_manager=manager)
    manifest = {}

    for name, task in tasks.items():
        docs = list(task.eval_docs)
        assert len(docs) == 100, (name, len(docs))
        manifest[name] = {
            "count": len(docs),
            "ordered_docs_sha256": hashlib.sha256(
                json.dumps(docs, sort_keys=True).encode()
            ).hexdigest(),
        }

    shutil.copyfile(
        VENDOR / "tinyBenchmarks/tinyBenchmarks/tinyBenchmarks.pkl", ROOT / "tinyBenchmarks.pkl"
    )
    (DEST / "tiny-manifest.json").write_text(json.dumps(manifest, indent=2))
    print("READY tinyBenchmarks", flush=True)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--non-agent", action="store_true")
    args = parser.parse_args()
    tasks = [prepare_ruler, prepare_tiny]
    assets = ["tiny-manifest.json"]
    if not args.non_agent:
        tasks.append(prepare_search)
        assets.extend(["browsecomp.json", "search-config.json"])
    DEST.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = [pool.submit(fn) for fn in tasks]

        for future in results:
            future.result()

    hashes = {
        str(p.relative_to(DEST)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in DEST.rglob("*.jsonl")
        if "ruler" in str(p)
    }
    (DEST / "prepared.json").write_text(
        json.dumps(
            {
                "ruler_hashes": hashes,
                "complete": True,
                "assets_sha256": {
                    name: hashlib.sha256((DEST / name).read_bytes()).hexdigest() for name in assets
                },
                "vendor_manifest": json.loads((ROOT / "runs/vendor-manifest.json").read_text()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
