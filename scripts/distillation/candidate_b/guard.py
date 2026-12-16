"""Offline, asymmetric leakage gate. Reject training rows, never mutate a test."""

import argparse
import hashlib
import json
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from records import DEFAULT, STRATA, digest, ids_of, lines, one, renderer, sha

from occ_distill.data.holdout_guard import TINY_SHOTS, references
from occ_distill.evaluation.matrix_search import questions

MODEL_SHA = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
TOK_GIT = "cb202bfe2e3c98645018a6d12f182a434c9d3e02"
THRESHOLD = 0.80
LEXICAL_VERSION = 2
QUESTION_SET_SHA = "6e71705c7388d9c86118d3c6b11ed9d5a871b0e7a7a518fc5eaf23137cf54378"
NORMAL = re.compile(r"[^\W_]+", re.U)
N = re.compile(r"\d+(?:[.,]\d+)*")


def canon(t, skeleton=False):
    t = unicodedata.normalize("NFKC", t).casefold()
    if skeleton:
        t = N.sub(" num ", t)
    return " ".join(NORMAL.findall(t))


def strings(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)
    elif isinstance(x, str):
        yield x


def protected(root, *, include_short=False):
    parent = root.parent
    tiny = parent / "report-evidence/job5/annekov_sid_noise_test_5/runs/evaluation/OCC"
    evaldir = parent / "data-audit-v2/base/evaluation"
    prompts, docs, fingerprint = references(tiny, evaldir)
    docs = {v for _, v in docs}
    texts = set(prompts.values())
    files = {}
    counts = Counter()
    api = set()

    def read(f):
        files[f.relative_to(parent).as_posix()] = sha(f)
        return json.loads(f.read_bytes())

    for k in TINY_SHOTS:
        f = (
            parent
            / "report-evidence/quant-answers-77-79/annekov_sid_noise_test_77/runs/evaluation/OCC"
            / (k + ".json")
        )
        rows = read(f)["records"]
        for r in rows:
            doc = r["details"]["doc"]
            texts.add(doc.get("question") or doc.get("ctx") or doc["sentence"])
            docs.update(strings(doc))
            docs.update(strings(r["details"]["arguments"]))
        counts[k] = len(rows)
    for f in (parent / "ruler-extension-41/verified/ruler").rglob("test.jsonl"):
        files[f.relative_to(parent).as_posix()] = sha(f)
        for row in lines(f):
            docs.add(row["input"])
            counts["ruler_extra"] += 1
    large = parent / "large-evaluation"
    pool = read(large / "pool.json")
    for row in pool.values():
        texts.add(row["question"])
        docs.update(strings(row))
    counts["original_pool"] = len(pool)
    inputs = read(large / "matrix-inputs.json")
    rubric = read(large / "matrix-rubric.json")
    if set(inputs) != set(rubric) or len(pool) != 2819:
        raise ValueError("bad evaluation inputs")
    for uid, r in inputs.items():
        texts.add(r["question"])
        docs.update(strings(r))
        docs.update(strings(rubric[uid]))
        for tool in r.get("tools", []):
            if "name" in tool:
                api.add(digest("api:" + tool["name"].lower()))
        counts["matrix_" + r["kind"]] += 1
    search = large / "search-cases-encoded.json"
    files[search.relative_to(parent).as_posix()] = sha(search)
    for case in questions(search):
        texts.add(case["query"])
        docs.add(case["answer"])
        counts["search"] += 1
    for file in sorted(
        [*(root / "raw").glob("deny_*.parquet"), *(parent / "transfer-unseen").glob("*.parquet")]
    ):
        files[file.relative_to(parent).as_posix()] = sha(file)
        for b in pq.ParquetFile(file).iter_batches(batch_size=1024):
            for r in b.to_pylist():
                t = r.get("question") or r.get("ctx") or r.get("sentence")
                if not t:
                    continue
                texts.add(t)
                docs.update(strings(r))
                if "sentence" in r:
                    texts.update(t.replace("_", r[p]) for p in ("option1", "option2") if p in r)
                counts[file.stem] += 1
    # Do not publish any raw test material with the package.
    semantic = sorted({t.strip() for t in texts if len(canon(t).split()) >= 4})
    meta = dict(
        legacy=fingerprint,
        files=files,
        counts=dict(counts),
        prompts=len(semantic),
        digest=digest(one(semantic)),
        api=len(api),
    )
    if (
        meta["digest"] != QUESTION_SET_SHA
        or meta["prompts"] != 90287
        or len(api) != 901
        or counts["ruler_extra"] != 120
    ):
        raise ValueError("protected evaluation coverage changed")
    # MiniLM is only applied to prompts with four words or more. Keep even
    # very short questions in the exact and numeric-skeleton filters.
    ordered = sorted({t.strip() for t in texts if canon(t)}) if include_short else semantic
    return ordered, docs, api, meta


class CpuEncoder:
    """Frozen local MiniLM, used exclusively to remove candidates. No OCC calls."""

    def __init__(self, root):
        import torch
        from tokenizers import Tokenizer
        from transformers import AutoModel

        path = root.parent / "data-audit-v2/minilm"
        data = (path / "tokenizer.json").read_bytes()
        if (
            sha(path / "model.safetensors") != MODEL_SHA
            or hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != TOK_GIT
        ):
            raise ValueError("Unexpected MiniLM checkpoint")
        self.tok = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tok.no_padding()
        self.tok.no_truncation()
        self.model = (
            AutoModel.from_pretrained(
                path, use_safetensors=True, trust_remote_code=False, local_files_only=True
            )
            .eval()
            .requires_grad_(False)
        )
        self.torch = torch
        torch.set_num_threads(4)

    def windows(self, strings_):
        for i, v in enumerate(strings_):
            x = self.tok.encode(v, add_special_tokens=False).ids
            for j in range(0, len(x), 128):
                yield i, [101, *x[j : j + 254], 102]
                if j + 254 >= len(x):
                    break

    def batches(self, strings_):
        torch = self.torch
        windows = sorted(self.windows(strings_), key=lambda v: len(v[1]))
        for offset in range(0, len(windows), 64):
            batch = windows[offset : offset + 64]
            width = max(len(x) for _, x in batch)
            toks = torch.tensor([x + [0] * (width - len(x)) for _, x in batch])
            mask = toks.ne(0).long()
            with torch.inference_mode():
                h = self.model(input_ids=toks, attention_mask=mask).last_hidden_state.float()
                emb = torch.nn.functional.normalize(
                    (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
                )
            yield [v[0] for v in batch], emb


def prepare_refs(root):
    path = root / "guard"
    path.mkdir(parents=True, exist_ok=True)
    texts, _, _, meta = protected(root)
    print("protected", len(texts), meta["counts"], flush=True)
    enc = CpuEncoder(root)
    out = []
    for i, (_, emb) in enumerate(enc.batches(texts)):
        out.append(emb)
        if i % 200 == 0:
            print("embedded", i * 64, flush=True)
    np.save(path / "protected.npy", enc.torch.cat(out).numpy())
    meta.update(model=MODEL_SHA, embeddings=sha(path / "protected.npy"), threshold=THRESHOLD)
    (path / "refs.json").write_text(one(meta) + "\n", "utf8")
    print("protected windows", sum(len(t) for t in out), flush=True)


def hashes(text, n=13):
    w = text.split()
    for i in range(len(w) - n + 1):
        yield hash(" ".join(w[i : i + n]))


class Lexical:
    def __init__(self, questions_, docs, api):
        self.exact = set()
        self.templates = set()
        self.shingles = set()
        self.api = api
        # Python's salted hashes are compared only inside a single process.
        for t in questions_:
            self.exact.add(canon(t))
            self.templates.add(canon(t, True))
        for t in set(questions_) | docs:
            clean = canon(t)
            if len(clean) >= 24 and clean.count(" ") >= 4:
                self.exact.add(clean)
            self.shingles.update(hashes(clean))

    def match(self, x, text):
        if self.api.intersection(x["anchors"]):
            return "schema"
        for t in [x["query"], *x["turns"]]:
            if canon(t) in self.exact or canon(t, True) in self.templates:
                return "template"
        # Scan all rendered roles, references included. Remove generic tool scaffolding.
        text = re.sub(r"(?s)</tools>.*?</IMPORTANT>", " ", text)
        return "overlap13" if any(v in self.shingles for v in hashes(canon(text))) else None


def prep_lexical(root):
    from time import monotonic

    stamp = monotonic()
    out = root / "guard"
    out.mkdir(parents=True, exist_ok=True)
    tok, _ = renderer()
    q, docs, api, meta = protected(root, include_short=True)
    gate = Lexical(q, docs, api)
    print(f"lexical index {len(gate.shingles):,} spans in {monotonic() - stamp:.1f}s", flush=True)
    del docs, q
    for k in STRATA:
        src = root / "stage" / (k + ".jsonl")
        fingerprint = sha(src)
        dest = out / (k + ".lex.json")
        if dest.is_file():
            old = json.loads(dest.read_bytes())
            if (old["source"], old["refs"], old.get("version")) == (
                fingerprint,
                meta["digest"],
                LEXICAL_VERSION,
            ):
                continue
        counts = Counter()
        dropped = []
        for x in lines(src):
            text = tok.decode(ids_of(x).tolist(), skip_special_tokens=False)
            reason = gate.match(x, text)
            if reason:
                dropped.append(x["sha"])
            counts[reason or "kept"] += 1
        dest.write_text(
            one(
                dict(
                    source=fingerprint,
                    refs=meta["digest"],
                    counts=dict(counts),
                    version=LEXICAL_VERSION,
                    drop=dropped,
                )
            )
            + "\n",
            "utf8",
        )
        print("lexical", k, dict(counts), flush=True)


def prep_semantic(root, parts=STRATA):
    out = root / "guard"
    info = json.loads((out / "refs.json").read_bytes())
    if info["embeddings"] != sha(out / "protected.npy") or info["model"] != MODEL_SHA:
        raise ValueError("bad exclusion index")
    enc = CpuEncoder(root)
    torch = enc.torch
    refs = torch.from_numpy(np.load(out / "protected.npy"))
    for k in parts:
        src = root / "stage" / (k + ".jsonl")
        dest = out / (k + ".sem.json")
        fingerprint = sha(src)
        if dest.is_file():
            old = json.loads(dest.read_bytes())
            if (old["source"], old["refs"], old.get("embeddings"), old.get("threshold")) == (
                fingerprint,
                info["digest"],
                info["embeddings"],
                THRESHOLD,
            ):
                continue
        # All actual questions including multi-turn queries. Long records have
        # an explicit question after the evidence, so strip document prefixes.
        rows = []
        indices = {}
        for x in lines(src):
            check = [x["query"]]
            if k in ("tool", "chat", "length", "turn", "search", "ace", "knowledge"):
                check.extend(x["turns"])
            for query in dict.fromkeys(check):
                v = canon(query)
                if len(v.split()) < 4:
                    continue
                if v not in indices:
                    indices[v] = len(indices)
            rows.append((x["sha"], [indices[canon(t)] for t in set(check) if canon(t) in indices]))
        scores = np.zeros(len(indices), dtype=np.float32)
        print(f"semantic {k} {len(indices)} queries", flush=True)
        for j, (ids, emb) in enumerate(enc.batches(indices)):
            if j and j % 250 == 0:
                print(f"semantic {k}: {j * 64} windows checked", flush=True)
            with torch.inference_mode():
                best = (emb @ refs.T).amax(dim=1)
            np.maximum.at(scores, ids, best.numpy())
        if not np.isfinite(scores).all():
            raise ValueError("non-finite similarity")
        dropped = [doc for doc, ix in rows if any(scores[i] >= THRESHOLD for i in ix)]
        keep = scores[scores < THRESHOLD]
        result = dict(
            source=fingerprint,
            refs=info["digest"],
            embeddings=info["embeddings"],
            queries=len(indices),
            threshold=THRESHOLD,
            max_clear=float(keep.max()) if keep.size else None,
            drop=dropped,
        )
        dest.write_text(one(result) + "\n", "utf8")
        print(f"semantic {k} excluded {len(dropped)} of {len(rows)}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("stage", choices=["lexical", "refs", "semantic"])
    p.add_argument("--parts", nargs="+", choices=STRATA, help="recheck selected semantic banks")
    args = p.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.stage == "semantic":
        prep_semantic(args.root, args.parts or STRATA)
    elif args.parts:
        p.error("--parts is for semantic verification only")
    else:
        {"lexical": prep_lexical, "refs": prepare_refs}[args.stage](args.root)


if __name__ == "__main__":
    main()
