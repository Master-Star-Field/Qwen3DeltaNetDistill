"""Offline-only integrity checks; no model inference, training, queue, or external logging."""

import argparse
from pathlib import Path

from records import DEFAULT, TOK

from occ_distill.candidate_b.artifacts import atomic
from occ_distill.candidate_b.audit import audit_prompts, panel_ready, tokenizer_at, verify_lock
from occ_distill.candidate_b.data import Corpus
from occ_distill.candidate_b.model import budget
from occ_distill.candidate_b.protocol import fingerprint, read, sha
from occ_distill.candidate_b.study import profiles


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--tokenizer", type=Path, default=TOK)
    p.add_argument("--panel-only", action="store_true")
    p.add_argument("--seal", action="store_true")
    p.add_argument("--b-plus", action="store_true")
    args = p.parse_args()
    if args.b_plus and args.seal:
        p.error("B+ reuses the existing signed B release. Do not reseal it.")
    root = args.root
    panel = root / "evaluation"
    panel_ready(panel, args.tokenizer)
    checks = audit_prompts(panel, tokenizer_at(args.tokenizer))
    print("Prompt identity", checks, flush=True)
    if args.panel_only:
        if args.seal:
            raise ValueError("cannot seal an incomplete release")
        return
    c, _ = profiles(args.b_plus)
    if args.seal:
        corpus = Corpus(root / "frozen", c)
        corpus.verify()
        proof = {
            "corpus": corpus.signature,
            "panel": sha(panel / "panel.json"),
            "config": fingerprint(c),
            "prompts": fingerprint(checks),
        }
        if (root / "release.json").exists() and read(root / "release.json") != proof:
            raise FileExistsError("use a new data release directory")
        atomic(root / "release.json", proof)
    proof = read(root / "release.json")
    if proof["prompts"] != fingerprint(checks):
        raise ValueError("prompt rendering drift")
    data = verify_lock(root, c, proof)
    print("Verified", data.meta["partitions"], budget(), sha(root / "release.json"))


if __name__ == "__main__":
    main()
