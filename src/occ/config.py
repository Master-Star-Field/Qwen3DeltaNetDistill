"""Minimal configuration contract for a side-effect-free scaffold preview."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunConfig:
    run_name: str
    seed: int
    output_dir: str

    @classmethod
    def load(cls, path: Path) -> "RunConfig":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or set(raw) != {"run_name", "seed", "output_dir"}:
            raise ValueError("Config must contain exactly run_name, seed, output_dir")
        for field in ("run_name", "output_dir"):
            if not isinstance(raw[field], str) or not raw[field].strip():
                raise ValueError(f"{field} must be a non-empty string")
        if type(raw["seed"]) is not int or raw["seed"] < 0:
            raise ValueError("seed must be a non-negative integer")
        return cls(**raw)

    def plan(self) -> dict:
        return {"mode": "dry-run", "training_implemented": False, **asdict(self)}
