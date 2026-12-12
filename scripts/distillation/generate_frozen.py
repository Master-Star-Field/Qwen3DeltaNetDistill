"""Generate from the sealed text-only Loop artifact on a CUDA worker, with raw tokenization.

This is single-request generation. Supply a fully rendered prompt. The model
does not require the teacher, the distillation checkpoint, or online downloads.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from occ_distill.evaluation.package_io import load, runtime


@torch.inference_mode()
def generate(folder, manifest, prompt, limit):
    from tokenizers import Tokenizer

    folder = folder.resolve(strict=True)
    ready = folder / "READY"
    if ready.resolve() != ready or ready.read_text(encoding="ascii").strip() != manifest:
        raise ValueError("Need the verified external SHA256 of the completed package")
    if not torch.cuda.is_available():
        raise RuntimeError("Run on a supported CUDA compute worker")
    if type(limit) is not int or not 1 <= limit <= 2048:
        raise ValueError("Use a continuation length from 1 to 2048 tokens")
    model, meta = load(folder, manifest)
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not 1 <= len(ids) <= 32768:
        raise ValueError("Use a rendered prompt of 1 to 32768 tokens")
    engine = runtime(model, meta)
    tokens = []
    eos = False
    try:
        # Capture uses three warm-up writes beyond the prompt.
        logits = engine.prefill([ids], max(8, limit), meta["vocab"]["pad"])
        if limit > 1:
            engine.capture()
        for step in range(limit):
            token = logits.argmax(-1)
            index = int(token.item())
            if index == meta["vocab"]["eos"]:
                eos = True
                break
            tokens.append(index)
            if step + 1 < limit:
                logits = engine.step(token[:, None])
    finally:
        engine.close()
    return dict(
        text=tokenizer.decode(tokens),
        input_tokens=len(ids),
        output_tokens=len(tokens),
        manifest=manifest,
        prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        stop_reason="eos" if eos else "limit",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output", type=Path, help="Write the JSON result to a new file")
    args = parser.parse_args()
    if args.output is not None and (args.output.exists() or args.output.is_symlink()):
        parser.error("Choose an unused path for the result")
    value = generate(args.folder, args.manifest_sha256, args.prompt, args.max_new_tokens)
    text = json.dumps(value, ensure_ascii=False)
    if args.output is None:
        print(text)
    else:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(text + "\n")


if __name__ == "__main__":
    main()
