"""Offline data boundary audit. No benchmark scores or prompts are exported to training."""

import argparse
import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from occ_distill.data.holdout_guard import (
    VERSION,
    HoldoutIndex,
    digest,
    references,
    turns,
)
from occ_distill.runtime.io import atomic_json, sha256

MODEL_SHA = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
TOKENIZER_SHA = "cb202bfe2e3c98645018a6d12f182a434c9d3e02"
THRESHOLD = 0.80


def entries(root, source_hashes):
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    for name in sorted(source_hashes):
        if not name.endswith(".jsonl") or "/evaluation/" in name:
            continue
        with (root / name).open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                if "ids" in row:
                    text = tokenizer.decode(row["ids"], skip_special_tokens=False)
                    key = row["record_id"]
                else:
                    text = row["prompt"] + "\n" + row["solution"]
                    key = row["id"]
                if not key or not text:
                    raise ValueError(f"Empty record in {name}")
                yield name, key, text


def lexical(root, sources, prompts, documents):
    guard = HoldoutIndex(prompts, documents)
    report = {}
    seen = set()
    for name, key, text in entries(root, sources):
        if (name, key) in seen:
            raise ValueError(f"Repeated ID in {name}")
        seen.add((name, key))
        row = report.setdefault(name, {"records": 0, "flags": {}})
        row["records"] += 1
        reasons = guard.scan(text)
        if reasons:
            row["flags"][key] = reasons
        if row["records"] % 1000 == 0:
            print(name, row["records"], len(row["flags"]), flush=True)
    return report


def semantic(root, sources, prompts, device):
    """Scan all message roles in overlapping windows without uploading any data."""
    import hashlib

    import torch
    import torch.nn.functional as F
    from transformers import AutoModel

    folder = root / "minilm"
    if sha256(folder / "model.safetensors") != MODEL_SHA:
        raise ValueError("Unexpected MiniLM checkpoint")
    data = (folder / "tokenizer.json").read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Unexpected MiniLM tokenizer")
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    cls = tokenizer.token_to_id("[CLS]")
    sep = tokenizer.token_to_id("[SEP]")
    pad = tokenizer.token_to_id("[PAD]")
    model = (
        AutoModel.from_pretrained(
            folder, local_files_only=True, use_safetensors=True, trust_remote_code=False
        )
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    if device == "cuda":
        model.half()

    def chunks(text):
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        for start in range(0, len(ids), 128):
            yield [cls, *ids[start : start + 254], sep]
            if start + 254 >= len(ids):
                break

    @torch.inference_mode()
    def embed(batch):
        width = max(map(len, batch))
        tokens = torch.tensor([x + [pad] * (width - len(x)) for x in batch], device=device)
        mask = tokens.ne(pad)
        hidden = model(input_ids=tokens, attention_mask=mask.long()).last_hidden_state.float()
        pooled = (hidden * mask[:, :, None]).sum(1) / mask.sum(1, keepdim=True)
        return F.normalize(pooled, p=2, dim=-1)

    protected = [
        (ref[0], window) for ref, text in sorted(prompts.items()) for window in chunks(text)
    ]
    labels, refs = zip(*protected, strict=True)
    bank = torch.cat([embed(refs[i : i + 64]) for i in range(0, len(refs), 64)]).T
    if not torch.isfinite(bank).all():
        raise ValueError("Invalid reference embedding")
    scores = {}
    batch = []
    windows = Counter()

    def run_batch():
        if not batch:
            return
        best, index = (embed([w for _, _, w in batch]) @ bank).max(dim=-1)
        if not torch.isfinite(best).all():
            raise ValueError("Invalid document similarity")
        for (name, key, _), value, i in zip(batch, best.tolist(), index.tolist(), strict=True):
            current = scores.setdefault(name, {})
            if key not in current or value > current[key][0]:
                current[key] = (value, labels[i])
        batch.clear()

    for name, key, text in entries(root, sources):
        segments = turns(text)
        if not segments:
            raise ValueError("Missing semantic audit segment")
        for segment in segments:
            for window in chunks(segment):
                batch.append((name, key, window))
                windows[name] += 1
                if len(batch) == 64:
                    run_batch()
        if len(scores.get(name, {})) % 500 == 1 and len(batch) < 5:
            print(name, windows[name], flush=True)
    run_batch()
    return {
        name: {
            "records": len(rows),
            "windows": windows[name],
            "flags": {key: pair for key, pair in rows.items() if pair[0] >= THRESHOLD},
            "max_below_threshold": max(
                (v for v, _ in rows.values() if v < THRESHOLD), default=None
            ),
        }
        for name, rows in scores.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tiny", type=Path, required=True)
    parser.add_argument("--mode", choices=("lexical", "semantic"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    root = args.root
    sources = json.loads((root / "source_sha256.json").read_text(encoding="utf-8"))
    for name, expected in sources.items():
        if (
            not (root / name).resolve().is_relative_to(root.resolve())
            or sha256(root / name) != expected
        ):
            raise ValueError(f"Changed input: {name}")
    prompts, documents, holdout = references(args.tiny, root / "base/evaluation")
    report = {
        "version": VERSION,
        "mode": args.mode,
        "holdout": holdout,
        "source_sha256": sources,
        "reference_counts": dict(Counter(x[0] for x in prompts)),
        "reference_fingerprint": digest(sorted(prompts)),
    }
    if args.mode == "lexical":
        report["files"] = lexical(root, sources, prompts, documents)
    else:
        report["model_sha256"] = MODEL_SHA
        report["threshold"] = THRESHOLD
        report["files"] = semantic(root, sources, prompts, args.device)
    for name, row in report["files"].items():
        print(name, row["records"], "flagged", len(row["flags"]), flush=True)
    atomic_json(root / (args.mode + ".json"), report)


if __name__ == "__main__":
    main()
