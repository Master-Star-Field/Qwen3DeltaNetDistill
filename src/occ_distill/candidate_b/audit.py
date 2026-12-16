"""Fail closed on incomplete or drifting data without loading OCC weights."""

import json
import hashlib
from pathlib import Path
from collections import Counter

from occ_distill.data.unseen_pairs import prepare
from occ_distill.evaluation.prompts import ruler_prompt
from occ_distill.evaluation.matrix_metrics import stamp

from .metrics import TINY_TASKS, TOKEN_LIMITS, N, checked
from .protocol import sha, read, fingerprint

BUNDLE = "occ-matrix-20261213-r1"


def check_files(base, files):
    base = Path(base).resolve(strict=True)
    for key, sig in files.items():
        f = base / key
        if base not in f.parents or f.resolve(strict=True) != f or sha(f) != sig:
            raise ValueError(f"unsafe or changed input {key}")


def panel_ready(path, tokenizer):
    path = Path(path)
    proof = sha(path / "panel.json")
    meta = read(path / "panel.json")
    if (path / "READY").read_text().strip() != proof or meta["sizes"] != N:
        raise ValueError("unfinished benchmark bundle")
    check_files(path, meta["files"])
    for k, v in meta["tokenizer"].items():
        if sha(Path(tokenizer) / k) != v:
            raise ValueError(f"changed tokenizer {k}")
    return proof


def check_search(folder, assets):
    # Read-only previously pinned corpus on the allocated worker.
    panel = read(assets / "assets.json")
    for key in ("search-cases-encoded.json", "assets.json"):
        if sha(folder / key) != sha(assets / key):
            raise ValueError("search revision mismatch")
    files = {
        Path(name).name: v["sha256"] for name, v in panel["browsecomp-plus-corpus"]["files"].items()
    }
    if not files:
        raise ValueError("missing search index shards")
    check_files(folder / "browsecomp-plus-corpus", files)
    return len(files)


def audit_prompts(path, tk):
    from .evaluate import matrix_batches

    if (tk.pad_token_id, tk.eos_token_id) != (248044, 248046):
        raise ValueError("wrong tokenizer markers")
    baseline = read(path / "baseline.json")
    for key in N:
        checked(key, baseline[key])

    def prompts(bench):
        return {str(r["id"]): r["prompt_sha256"] for r in baseline[bench]}

    seen = Counter()
    cases = read(path / "matrix-inputs.json")
    for kind in TOKEN_LIMITS:
        name = {
            "gsm8k": "GSM8K",
            "math": "MATH-clean",
            "irrelevance": "BFCL-40",
            "bfcl": "BFCL-Python",
            "memory": "BFCL-History",
            "first": "BFCL-First",
        }[kind]
        digests = prompts(name)
        for batch, _ in matrix_batches(cases, kind, tk):
            for key, ids in batch:
                if stamp(ids) != digests[str(key)]:
                    raise ValueError(f"prompt drift for {name}/{key}")
                seen[kind] += 1
    ruler = prompts("RULER")
    for file in sorted((path / "ruler").glob("*/*/test.jsonl")):
        k, n = file.parent.name, file.parent.parent.name
        with file.open(encoding="utf8") as stream:
            for line in stream:
                row = json.loads(line)
                ids = ruler_prompt(tk, row)
                if (
                    len(ids) > int(n)
                    or hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                    != ruler[f"{k}-{n}-{row['index']}"]
                ):
                    raise ValueError("RULER template changed")
                seen["RULER"] += 1
    if seen["RULER"] != 120:
        raise ValueError("incomplete RULER")
    for bench in TINY_TASKS:
        rows = read(path / "tiny" / (bench + ".json"))
        ref = prompts(bench)
        if len(rows) != N[bench] or len({r["id"] for r in rows}) != N[bench]:
            raise ValueError("bad archived tiny count")
        for row in rows:
            if stamp(row["arguments"]) != ref[str(row["id"])]:
                raise ValueError("bad archived tiny arguments")
            for ctx, value in row["arguments"]:
                if not ctx:
                    raise ValueError("empty question")
                if bench != "tinyGSM8k":
                    first = tk(ctx.rstrip(), add_special_tokens=False).input_ids
                    ids = tk(ctx + value, add_special_tokens=False).input_ids
                    if not 0 < len(first) < len(ids):
                        raise ValueError("empty tiny answer")
                seen[bench] += 1
    _, transfer = prepare(
        read(path / "transfer.json"), "C", lambda text: tk.encode(text, add_special_tokens=False)
    )
    return dict(counts=dict(seen), transfer=transfer, panel=sha(path / "panel.json"))


def tokenizer_at(folder):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(folder), local_files_only=True, trust_remote_code=False
    )


def verify_lock(root, c, lock, *, verify_corpus=True):
    from .data import Corpus

    if fingerprint(c) != lock["config"] or sha(root / "evaluation/panel.json") != lock["panel"]:
        raise ValueError("wrong candidate B data release")
    corpus = Corpus(root / "frozen", c)
    if corpus.signature != lock["corpus"]:
        raise ValueError("wrong training release")
    if verify_corpus:
        corpus.verify()
    return corpus
