"""Make candidate banks. Reads only locally pinned inputs and writes outside the repo."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from fetch import verify_local
from records import DEFAULT, STRATA, Stage, one, renderer, sha


def build(s):
    if s.name in {"ace", "knowledge", "tool", "search", "chat", "turn", "length"}:
        from dialogues import agent

        agent(s)
    elif s.name in {"repeat", "contrast", "graph", "history", "memory", "dm"}:
        from generated import generate

        generate(s)
    else:
        from academic import curate

        curate(s)


class DigestWriter:
    """Replay staging into a streaming hash without creating a second corpus."""

    def __init__(self):
        self.stream = hashlib.sha256()

    def write(self, text):
        self.stream.update(text.encode("utf8"))


def replay(name, root, tok, tpl):
    writer = DigestWriter()
    s = Stage(name, root, writer, tok, tpl)
    build(s)
    path = root / "stage" / (name + ".jsonl")
    meta = json.loads(path.with_suffix(".stats.json").read_bytes())
    if not (s.stats["kept"] and writer.stream.hexdigest() == sha(path) == meta["sha256"]):
        raise ValueError(f"non-reproducible stage {name}")
    print(name, "reproduced", s.stats["kept"], "records", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("parts", nargs="*", metavar="STRATUM")
    args = parser.parse_args()
    if not set(args.parts) <= set(STRATA):
        parser.error("unknown source name")
    verify_local(args.root / "raw")
    tok, tpl = renderer()
    out = args.root / "stage"
    out.mkdir(exist_ok=True, parents=True)
    for name in args.parts or STRATA:
        if args.verify_only:
            replay(name, args.root, tok, tpl)
            continue
        dest = out / (name + ".jsonl")
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w", encoding="utf8", newline="\n") as f:
            s = Stage(name, args.root, f, tok, tpl)
            build(s)
        if not s.stats["kept"]:
            raise ValueError(f"{name}: empty after filters {s.stats}")
        os.replace(tmp, dest)
        report = {"stats": dict(s.stats), "length_512": dict(s.sizes), "sha256": sha(dest)}
        dest.with_suffix(".stats.json").write_text(one(report) + "\n", encoding="utf8")
        print(name, dict(s.stats), flush=True)


if __name__ == "__main__":
    main()
