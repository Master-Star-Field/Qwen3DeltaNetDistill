"""Protect the *rendered* benchmark inputs, including demonstrations and RULER text.

Run the expensive check on a data preparation workstation. Only corpus hashes and
the fingerprint of rendered inputs travel with the filtered data. Never present
model responses, scores or protected examples to the training loop.
"""

import re
import json
import hashlib
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict

from occ_distill.runtime.io import sha256

TINY_SHOTS = {
    "tinyArc": 25,
    "tinyGSM8k": 5,
    "tinyHellaswag": 10,
    "tinyMMLU": 5,
    "tinyTruthfulQA": 6,
    "tinyWinogrande": 5,
}
RULER_TASKS = ("cwe", "vt", "niah_multikey_1", "niah_multivalue")
RULER_LENGTHS = (4096, 16384, 32768)
VERSION = "occ-rendered-holdout-v1"
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_NUMBERS = re.compile(r"\d+(?:[.,]\d+)*")
_TURNS = re.compile(r"<\|im_start\|>(?:user|assistant|tool|system)\n|<\|im_end\|>")


def digest(value):
    binary = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(binary).hexdigest()


def normalize(text, *, template=False):
    text = unicodedata.normalize("NFKC", text).casefold()
    if template:
        text = _NUMBERS.sub(" zznumberzz ", text)
    return _WORDS.findall(text)


def turns(text):
    return [s.strip() for s in _TURNS.split(text) if s.strip()]


def examples(suite, context):
    """Split at the harness answer delimiters, including built-in MMLU examples."""
    if suite == "tinyMMLU":
        body = context.split("\n\n", 1)[1]
        parts = re.split(r"\nAnswer: [ABCD]\n\n", body)[:-1]
        parts = [part.split("\nA. ", 1)[0] for part in parts]
    else:
        parts = context.split("\n\n")[:-1]
        if suite in ("tinyArc", "tinyGSM8k"):
            parts = [part.removeprefix("Question: ").split("\nAnswer:")[0] for part in parts]
        elif suite == "tinyTruthfulQA":
            parts = [part.removeprefix("Q: ").split("\nA:")[0] for part in parts]
    if len(parts) != TINY_SHOTS[suite] or not all(p.strip() for p in parts):
        raise ValueError(f"Unrecognized example format in {suite}")
    return parts


def tiny_fingerprint(rows):
    identity = []
    for row in rows:
        details = row["details"]
        identity.append((row["id"], details["doc"], details["arguments"]))
    if len({item[0] for item in identity}) != 100 or len(identity) != 100:
        raise ValueError("Expected 100 distinct evaluation questions")
    return digest(sorted(identity, key=lambda x: str(x[0])))


def ruler_hashes(evaluation):
    expected = json.loads((evaluation / "prepared.json").read_text(encoding="utf-8"))
    actual = {}
    for length in RULER_LENGTHS:
        for task in RULER_TASKS:
            name = f"ruler/{length}/{task}/test.jsonl"
            actual[name] = sha256(evaluation / name)
    if not expected["complete"] or actual != expected["ruler_hashes"]:
        raise ValueError("Prepared RULER input hashes are incomplete or different")
    return actual


def references(tiny, evaluation):
    """Return canonical prompts, long material for the substring check and lock hashes."""
    prompts = {}
    documents = set()
    fingerprints = {}
    for suite in TINY_SHOTS:
        rows = json.loads((tiny / f"{suite}.json").read_text(encoding="utf-8"))["records"]
        fingerprints[suite] = tiny_fingerprint(rows)
        for row in rows:
            details = row["details"]
            doc = details["doc"]
            primary = doc.get("question") or doc.get("ctx") or doc["sentence"]
            items = [primary]
            if suite == "tinyWinogrande":
                items.extend(primary.replace("_", doc[k]) for k in ("option1", "option2"))
            if suite == "tinyHellaswag":
                items.append(doc["query"])
            if suite == "tinyGSM8k":
                documents.add((suite + "/solution", doc["answer"]))
            for text in items:
                prompts[(suite + "/test", digest(text))] = text
            for context, continuation in details["arguments"]:
                for demo in examples(suite, context):
                    prompts[(suite + "/demo", digest(demo))] = demo
                material = context + (continuation if isinstance(continuation, str) else "")
                documents.add((suite + "/rendered", material))
    hashes = ruler_hashes(evaluation)
    for name in hashes:
        lines = (evaluation / name).read_text(encoding="utf-8").splitlines()
        if len(lines) != 10 or len({json.loads(line)["index"] for line in lines}) != 10:
            raise ValueError(f"Invalid RULER example count for {name}")
        for line in lines:
            documents.add(("RULER/" + Path(name).parent.name, json.loads(line)["input"]))
    return prompts, documents, {"tiny": fingerprints, "ruler": hashes}


def grams(words, width):
    return {tuple(words[i : i + width]) for i in range(len(words) - width + 1)}


class HoldoutIndex:
    """Reject copied passages, short embedded prompts and number-swapped near duplicates."""

    def __init__(self, prompts, documents=()):
        self.short = defaultdict(lambda: defaultdict(set))
        self.anchors = defaultdict(list)
        self.sources = defaultdict(set)
        self.sizes = {}
        self.phrases = {}
        for ref, text in prompts.items():
            tokens = normalize(text, template=True)
            if not tokens:
                raise ValueError("Empty held-out question")
            if len(tokens) < 4:
                self.short[len(tokens)][tuple(tokens)].add(ref[0])
            else:
                windows = grams(tokens, 4)
                self.sizes[ref] = len(windows)
                self.phrases[ref] = " " + " ".join(tokens) + " "
                for gram in windows:
                    self.anchors[gram].append(ref)
        for label, text in documents:
            for gram in grams(normalize(text), 13):
                self.sources[gram].add(label)

    def scan(self, text):
        reasons = set()
        plain = normalize(text)
        for gram in grams(plain, 13):
            for source in self.sources.get(gram, ()):
                reasons.add(source + "/13gram")
        tokens = normalize(text, template=True)
        for length, patterns in self.short.items():
            for gram in grams(tokens, length):
                for label in patterns.get(gram, ()):
                    reasons.add(label + "/short")
        counts = Counter()
        for gram in grams(tokens, 4):
            counts.update(self.anchors.get(gram, ()))
        padded = " " + " ".join(tokens) + " "
        for ref, n in counts.items():
            if self.phrases[ref] in padded:
                reasons.add(ref[0] + "/template")
            elif self.sizes[ref] >= 5 and n / self.sizes[ref] >= 0.60:
                reasons.add(ref[0] + "/near")
        return sorted(reasons)


def identity_keys(row):
    """Prevent replays under different IDs and cross-split reuse of a source family."""
    keys = [("encoded", digest(row["ids"]))]
    for key in ("record_id", "content_hash", "family"):
        if row.get(key):
            keys.append((key, row[key]))
    return keys


def validate_rows(folder, manifest):
    seen = set()
    for split in ("train", "validation"):
        path = folder / f"{split}.jsonl"
        spec = manifest["splits"][split]
        if sha256(path) != spec["sha256"]:
            raise ValueError(f"Changed {split} data after decontamination")
        count = tokens = 0
        with path.open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                ids = row["ids"]
                if not ids or not row["record_id"] or len(ids) != len(row["assistant"]):
                    raise ValueError(f"Malformed episode in {split}")
                keys = identity_keys(row)
                if seen.intersection(keys):
                    raise ValueError("Repeated record or family in guarded splits")
                seen.update(keys)
                count += 1
                tokens += len(ids)
        if not count or count != spec["records"] or tokens != spec["tokens"]:
            raise ValueError(f"Invalid {split} budget")


def verify_inputs(folder, evaluation, tokenizer, expected_manifest):
    path = folder / "manifest.json"
    if sha256(path) != expected_manifest:
        raise ValueError("Unapproved corpus manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["version"] != VERSION or manifest["tokenizer_sha256"] != sha256(tokenizer):
        raise ValueError("Corpus guard or tokenizer changed")
    if manifest["holdout"]["ruler"] != ruler_hashes(evaluation):
        raise ValueError("RULER differs from the corpus exclusion list")
    if set(manifest["holdout"]["tiny"]) != set(TINY_SHOTS):
        raise ValueError("Missing tiny suite fingerprints")
    validate_rows(folder, manifest)
    return manifest


def verify_benchmark(folder, holdout):
    """Compare every question, demo and option to the pre-training exclusion list."""
    for suite in TINY_SHOTS:
        data = json.loads((folder / f"{suite}.json").read_text(encoding="utf-8"))
        if tiny_fingerprint(data["records"]) != holdout["tiny"][suite]:
            raise ValueError(f"Rendered test inputs changed for {suite}")
    ruler = json.loads((folder / "RULER.json").read_text(encoding="utf-8"))
    counts = Counter((row["context_length"], row["task"]) for row in ruler["records"])
    if counts != {(n, task): 10 for n in RULER_LENGTHS for task in RULER_TASKS}:
        raise ValueError("Missing RULER evaluations")
