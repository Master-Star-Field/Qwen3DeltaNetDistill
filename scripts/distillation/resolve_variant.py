"""Resolve a per-job protocol before installing or opening a Comet experiment."""

import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--gpu-profile", choices=["a100-80gb", "h100-80gb"])
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[2] / "configs/distillation"
    variants = json.loads((source / "variants.json").read_text())
    if args.variant not in variants:
        parser.error(f"Unknown variant: {args.variant}")

    spec = variants[args.variant]
    protocol = json.loads((source / "training.json").read_text())
    protocol["protocol_id"] = f"occ-{args.variant}-3to1-full-width-v1"
    protocol["placement_plan"]["architecture"].update(
        variant=args.variant, address_rows=spec["address_rows"]
    )
    protocol["recurrent_protocol"]["chunks_tokens"] = spec["chunks_tokens"]
    if args.gpu_profile:
        gpu = {"a100-80gb": "A100", "h100-80gb": "H100"}[args.gpu_profile]
        protocol["protocol_id"] += f"-{gpu.lower()}"
        protocol["execution"] = {
            "gpu": f"{gpu} 80 GB",
            "training_microbatch_conversations": 1,
            "evaluation_prefill_tokens": 256,
        }
    args.destination.mkdir(parents=True, exist_ok=True)
    training = args.destination / "training.json"
    payload = json.dumps(protocol, indent=2, ensure_ascii=False) + "\n"
    if training.exists() and training.read_text(encoding="utf-8") != payload:
        raise ValueError(f"Existing training protocol differs: {training}")
    training.write_text(payload, encoding="utf-8")
    for name in ("evaluation.json", "sources.lock.json", "evaluation_subsets.json"):
        target = args.destination / name
        if target.exists() and target.read_bytes() != (source / name).read_bytes():
            raise ValueError(f"Existing configuration differs: {target}")
        shutil.copyfile(source / name, target)


if __name__ == "__main__":
    main()
