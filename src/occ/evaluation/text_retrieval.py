"""Sentence retrieval on official SQuAD train/dev splits with frozen text features."""

import json
import os
import re
from pathlib import Path
from urllib.request import urlretrieve

import torch

DATA_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
SQUAD_SENTENCES = 24
HOTPOT_SENTENCES = 64


def squad_examples(data, rng, limit):
    rows = []
    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            context = paragraph["context"]
            spans = list(re.finditer(r"\S.*?(?:[.!?](?=\s+|$)|$)", context, re.DOTALL))
            if not 2 <= len(spans) <= SQUAD_SENTENCES:
                continue
            sentences = [match.group() for match in spans]
            for qa in paragraph["qas"]:
                targets = {
                    i
                    for i, match in enumerate(spans)
                    for answer in qa["answers"]
                    if match.start() <= answer["answer_start"]
                    and answer["answer_start"] + len(answer["text"]) <= match.end()
                }
                if targets:
                    rows.append((sentences, qa["question"], sorted(targets)))
    rng.shuffle(rows)
    return rows[:limit]


def hotpot_examples(data, rng, limit):
    rows = []
    for row in data:
        evidence = {tuple(fact) for fact in row["supporting_facts"]}
        sentences, positions = [], set()
        for title, paragraph in row["context"]:
            for index, sentence in enumerate(paragraph):
                if (title, index) in evidence:
                    positions.add(len(sentences))
                sentences.append(f"{title}: {sentence}")
        if len(evidence) == len(positions) == 2 and 2 <= len(sentences) <= HOTPOT_SENTENCES:
            rows.append((sentences, row["question"], sorted(positions)))
    rng.shuffle(rows)
    return rows[:limit]


def load_features(root: Path, train_size: int, eval_size: int, device: str, task="squad"):
    from random import Random

    from transformers import AutoModel, AutoTokenizer

    model_path = os.environ.get("OCC_ENCODER_PATH", ENCODER)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    encoder = AutoModel.from_pretrained(model_path).to(device).eval()
    result = []
    for split, limit in (("train", train_size), ("dev", eval_size)):
        if task == "hotpot":
            path = Path(os.environ["OCC_HOTPOT_ROOT"]) / f"hotpot-{split}.json"
            parse = hotpot_examples
        else:
            path = Path(os.environ.get("OCC_SQUAD_ROOT", str(root))) / f"{split}-v1.1.json"
            if not path.exists():
                if path.parent != root:
                    raise FileNotFoundError(path)
                urlretrieve(f"{DATA_URL}/{path.name}", path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
            parse = squad_examples
        rows = parse(json.loads(path.read_text(encoding="utf-8")), Random(321), limit)
        if len(rows) < limit:
            raise ValueError(f"Requested {limit} usable rows from {path}, got {len(rows)}")
        texts = list(dict.fromkeys(t for s, q, _ in rows for t in (*s, q)))
        lookup: dict[str, torch.Tensor] = {}
        with torch.inference_mode():
            for offset in range(0, len(texts), 64):
                group = texts[offset : offset + 64]
                inp = tokenizer(
                    group, padding=True, truncation=True, max_length=128, return_tensors="pt"
                ).to(device)
                features = encoder(**inp).last_hidden_state
                mask = inp.attention_mask.unsqueeze(-1)
                pooled = (features * mask).sum(1) / mask.sum(1)
                lookup.update(zip(group, pooled.cpu(), strict=True))
        result.append(
            [(torch.stack([lookup[t] for t in (*s, q)]), targets) for s, q, targets in rows]
        )
    return result


def text_batch(rows, device, slots=SQUAD_SENTENCES):
    vectors, targets = zip(*rows, strict=True)
    lengths = torch.tensor([len(row) for row in vectors], device=device)
    x = torch.nn.utils.rnn.pad_sequence(vectors, batch_first=True).to(device)
    mask = torch.arange(x.size(1), device=device)[None] < lengths[:, None]
    valid = torch.arange(slots, device=device)[None] < (lengths - 1)[:, None]
    labels = torch.zeros_like(valid)
    for i, answers in enumerate(targets):
        labels[i, answers] = True
    return x, lengths - 1, mask, valid, labels
