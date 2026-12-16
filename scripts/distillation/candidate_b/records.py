"""CPU-only conversion. Never execute an input field, including tools and dataset scripts."""

import base64
import hashlib
import json
import re
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

DEFAULT = Path("../candidate-b-106")
TOK = Path("../report-evidence/tokenizer-repro")
TOK_SHA = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
TPL_SHA = "69aea19e6d3aee0243e11591579af368b192581138e2b7cb1a45474a47f25359"
FORBID = re.compile(r"<\||</?(?:tool_response|tool_call|think|function|parameter)(?:[=>])", re.I)
REPLY = re.compile(r"<\|im_start\|>assistant\n(?:<think>\n\n</think>\n\n)?(.*?)<\|im_end\|>", re.S)
REJECT = re.compile(
    r"\b(?:GSM8K|ARC.Challenge|HellaSwag|TruthfulQA|MATH.500|WinoGrande|MMLU|BFCL|"
    r"BrowseComp|benchmark solution|model answer key|RULER.120)\b",
    re.I,
)
STRATA = (
    "ace",
    "tool",
    "knowledge",
    "repeat",
    "contrast",
    "graph",
    "dm",
    "nm4",
    "fm",
    "sci",
    "fw",
    "fever",
    "cosmo",
    "mq",
    "search",
    "chat",
    "turn",
    "length",
    "cite",
    "history",
    "memory",
)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


def one(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def lines(path):
    with path.open("rb") as f:
        for row in f:
            if row.endswith(b"\n"):
                yield json.loads(row)


def source(root, name):
    base = root / "raw"
    if name == "knowledge":
        name = "knowledge_extended"
    if name == "search":
        name = "search_full"
    if name == "ace":
        yield from json.loads((base / "ace.json").read_bytes())
    elif (base / f"{name}.parquet").is_file():
        files = ["nm4", "nm4_more"] if name == "nm4" else [name]
        for f in files:
            for batch in pq.ParquetFile(base / f"{f}.parquet").iter_batches(batch_size=128):
                yield from batch.to_pylist()
    else:
        yield from lines(base / (name + ".jsonl"))


def pair(q, a):
    return [dict(role="user", content=q), dict(role="assistant", content=a)]


def bad_message(message):
    raise ValueError(message)


def ids_of(obj):
    return np.frombuffer(base64.b64decode(obj["b"], validate=True), dtype="<u4")


def renderer(root=TOK):
    if sha(root / "tokenizer.json") != TOK_SHA or sha(root / "chat_template.jinja") != TPL_SHA:
        raise ValueError("tokenizer or template drift")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
    )
    env.globals["raise_exception"] = bad_message
    env.filters["tojson"] = partial(json.dumps, ensure_ascii=False)
    tpl = env.from_string((root / "chat_template.jinja").read_text("utf8"))
    return tok, tpl


class Stage:
    """A record is always complete. Offsets identify the supervised assistant spans."""

    def __init__(self, name, root, f, tok, tpl):
        self.name, self.root, self.f = name, root, f
        self.tok, self.tpl = tok, tpl
        self.stats = Counter()
        self.sizes = Counter()
        self.seen = set()

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def reject(self, reason):
        self.stats[reason] += 1
        return False

    def put(
        self,
        uid,
        family,
        messages,
        *,
        verified=False,
        tools=None,
        raw=None,
        turns=None,
        tag="",
        limit=3584,
        semantic=None,
        extra=None,
        answer_max=0,
        choice=None,
        anchors=None,
        min_len=24,
    ):
        if not messages or messages[-1]["role"] != "assistant":
            return self.reject("unfinished")
        # No template or tool injection from untrusted upstream rows.
        body = one([messages, tools])
        if FORBID.search(body) or REJECT.search(body):
            return self.reject("markers")
        questions = [m["content"].strip() for m in messages if m["role"] == "user"]
        if not questions or not questions[-1]:
            return self.reject("empty_prompt")
        if raw is None:
            text = self.tpl.render(
                messages=messages, tools=tools, enable_thinking=False, add_generation_prompt=False
            )
            found = list(REPLY.finditer(text))
            if len(found) != sum(m["role"] == "assistant" for m in messages):
                return self.reject("role_count")
            if turns is not None and len(turns) != len(found):
                return self.reject("mask_length")
            active = [m for j, m in enumerate(found) if turns is None or turns[j]]
            if not active or active[-1] != found[-1] or not all(m[1].strip() for m in active):
                return self.reject("no_target")
            if text.count("<|im_start|>") != text.count("<|im_end|>"):
                return self.reject("incomplete_template")
            enc = self.tok.encode(text, add_special_tokens=False)
            ids = enc.ids
            if not min_len <= len(ids) <= limit:
                return self.reject("length")
            from bisect import bisect_left

            starts = [a for a, _ in enc.offsets]
            spans = [
                [bisect_left(starts, m.start(1)), bisect_left(starts, m.end())] for m in active
            ]
            if any(a >= b or ids[b - 1] != 248046 for a, b in spans):
                return self.reject("invalid_end")
        else:
            prompt, response = raw
            if not prompt or not response.strip() or FORBID.search(prompt + response):
                return self.reject("raw")
            ids = self.encode(prompt)
            start = len(ids)
            ids += self.encode(response) + [248044]
            spans = [[start, len(ids)]]
            if not min_len <= len(ids) <= limit:
                return self.reject("length")
        if answer_max and spans[-1][1] - spans[-1][0] > answer_max:
            return self.reject("answer_max")
        if choice and not set(choice["positive"]) <= set(choice["all"]):
            raise ValueError("unavailable gold choice")
        if choice and ids[spans[-1][0]] not in choice["positive"]:
            return self.reject("choice_first_token")
        buf = np.asarray(ids, dtype="<u4").tobytes()
        doc = hashlib.sha256(buf).hexdigest()
        if doc in self.seen:
            return self.reject("duplicate")
        self.seen.add(doc)
        out = dict(
            src=self.name,
            uid=str(uid),
            group=digest(family),
            n=len(ids),
            sha=doc,
            a=spans,
            verified=bool(verified),
            kind=tag,
            query=semantic or questions[-1],
            turns=questions,
            anchors=sorted({digest(v) for v in anchors or []}),
            b=base64.b64encode(buf).decode(),
        )
        if extra:
            out["extra"] = extra
        if choice:
            out["choice"] = choice
        self.f.write(one(out) + "\n")
        self.stats["kept"] += 1
        self.stats["tokens"] += len(ids)
        self.sizes[len(ids) // 512] += 1
        return True

    def qa(self, uid, family, q, a, **kw):
        return self.put(uid, family, pair(q, a), **kw)
