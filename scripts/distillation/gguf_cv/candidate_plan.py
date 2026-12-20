"""Frozen Candidate B projection allocations. Preserve the same router and student geometry."""

from __future__ import annotations

import json
import math
from pathlib import Path

from layout import LIMIT, check
from tracking import write

PANEL = "e3dcc63117a5b75b969c80967d1a96bac141c5f1eb7d4b55e7905575ad58ca18"
FILES = {
    "bf16.safetensors": "1790a0c0fd98fd7be585fe81f3021d2c7df3b04677eade5004df681ce1e07191",
    "packed.safetensors": "510e3445bdae4c38b176a7f0389e2c8e88d105f5f3bc9043485ed8fef5af13a6",
    "router.safetensors": "dfa28e9b8a6afa97fe705f89864f2ddb22f96c0a920ac426b7ee11cc51084c3f",
    "policy.json": "597ca29b2f93c7fa78d15d0f565b255f89a42c7821acf5bb788a2e5b2489a6e5",
    "student.json": "cb797b7afe36a468e90a36e47b40023811371ba5a2da6de7ad7e731e603efa1e",
}
NATIVE = "NativeB"
PACKED = "B"
EMB = "embedding.weight"
KEYS = (
    "NativeB",
    "B",
    "V16",
    "Down16",
    "Protect",
    "ProtectFlip",
    "K6_attention",
    "K4_attention",
    "KM_attention",
    "KM_flip",
    "K6_vocab",
    "KM_core",
    "KM_joint",
    "K6_vocab_W8_attention",
)
DOWN16 = (3, 15, 27, 31)
FLIP = (7, 11, 19, 23)
BASE_SIZE = 2631134260
DIRECT = 5168483380


def header(path):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        check(0 < n < 1_000_000, "header length")
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    last = 0
    for v in sorted(h.values(), key=lambda x: x["data_offsets"][0]):
        pos, end = v["data_offsets"]
        check(
            last == pos
            and end - pos == math.prod(v["shape"]) * {"BF16": 2, "I8": 1, "U8": 1}[v["dtype"]],
            "tensor layout",
        )
        last = end
    check(n + 8 + last == path.stat().st_size, "incomplete checkpoint")
    return n + 8, h


def schedule(tag):
    check(tag in KEYS, "unknown allocation")
    mapping = {}
    mapping[EMB] = "Q6_K" if tag in ("K6_vocab", "KM_joint", "K6_vocab_W8_attention") else "W8"
    for g in range(8):
        for f in ("down_proj", "gate_proj", "up_proj", "in_proj_qkv", "in_proj_z", "out_proj"):
            key = f"cells.{g}.projections.{f}.weight"
            mapping[key] = "W8"
            if tag in ("KM_core", "KM_joint"):
                # Every three-visit group in the public map protects at least one QKV and down.
                mapping[key] = "Q6_K" if f in ("in_proj_qkv", "down_proj") else "Q4_K"
        layer = 4 * g + 3
        for f in (
            "mlp.down_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
        ):
            key = f"attention.{g}.{f}.weight"
            v = f == "self_attn.v_proj"
            down = f == "mlp.down_proj"
            kind = "W6"
            if (v and tag in ("V16", "Protect", "ProtectFlip")) or (
                down
                and (
                    (tag in ("Down16", "Protect") and layer in DOWN16)
                    or (tag == "ProtectFlip" and layer in FLIP)
                )
            ):
                kind = "BF16"
            if tag == "K6_attention":
                kind = "Q6_K"
            if tag in ("K4_attention", "KM_attention", "KM_flip", "KM_joint"):
                protect = layer in (FLIP if tag == "KM_flip" else DOWN16)
                kind = "Q6_K" if tag != "K4_attention" and protect and (v or down) else "Q4_K"
            if tag == "K6_vocab_W8_attention":
                kind = "W8"
            mapping[key] = kind
    check(len(mapping) == 105, "matrix count")
    return dict.fromkeys(mapping, "BF16") if tag == NATIVE else mapping


def bytes_for(k, n):
    check(n % 256 == 0, "block alignment")
    return n // 256 * {"BF16": 512, "W6": 200, "W8": 264, "Q4_K": 144, "Q6_K": 210}[k]


def budget(weights, packed, router):
    def size(r):
        return r["data_offsets"][1] - r["data_offsets"][0]

    starts = schedule(PACKED)
    native = sum(map(size, weights.values()))
    current = sum(map(size, packed.values()))
    tail = sum(map(size, router.values()))
    check((native, current, tail) == (5167155636, 2629806516, 1327744), "reference budget")
    check(
        set(weights) == set(packed).difference(k + ".scale" for k in starts),
        "unexpected extra tensors",
    )
    check(len(packed) - len(weights) == len(starts) == 105, "bank count")
    static = tail + sum(size(v) for k, v in weights.items() if k not in starts)
    numel = {}
    for k, target in starts.items():
        m, n = weights[k]["shape"]
        check(n % 256 == 0 and weights[k]["dtype"] == "BF16", "source type or row alignment")
        numel[k] = m * n
        check(
            size(packed[k]) + size(packed[k + ".scale"]) == bytes_for(target, m * n),
            "stored W6 or W8",
        )
    totals = {}
    for tag in KEYS:
        total = static + sum(bytes_for(kind, numel[k]) for k, kind in schedule(tag).items())
        check(tag == NATIVE or total <= LIMIT, "over budget")
        totals[tag] = total
    check(totals[NATIVE] == DIRECT and totals[PACKED] == BASE_SIZE, "controls")
    check(
        totals["Protect"] == totals["ProtectFlip"] == 2771708980
        and totals["KM_attention"] == totals["KM_flip"],
        "matched budgets",
    )
    return totals


def run_name(tag):
    return f"annenkov_cv_{19 + KEYS.index(tag)}"


def job(tag, totals):
    """Full static configuration for a logical run. Only eligible large matrices vary."""
    controls = {
        "NativeB": None,
        "B": "NativeB",
        "V16": "B",
        "Down16": "B",
        "Protect": "B",
        "ProtectFlip": "Protect",
        "K6_attention": "B",
        "K4_attention": "B",
        "KM_attention": "K4_attention",
        "KM_flip": "KM_attention",
        "K6_vocab": "B",
        "KM_core": "B",
        "KM_joint": "B",
        "K6_vocab_W8_attention": "K6_vocab",
    }
    return dict(
        name=run_name(tag),
        variant=tag,
        control=run_name(controls[tag]) if controls[tag] else None,
        reference=run_name(NATIVE),
        panel_sha256=PANEL,
        steps=90,
        positions=3685,
        training_steps=0,
        sample_counts={"replay": 30, "new": 60},
        position_counts={"replay": 1124, "new": 2561},
        seed=92172026,
        freeze=True,
        route="full",
        router_active=False,
        router_in_budget=True,
        budget=LIMIT,
        bytes=totals[tag],
        eligible=totals[tag] <= LIMIT,
        source_files=FILES,
        allocation=schedule(tag),
    )


def specification(totals):
    return dict(
        runs={tag: run_name(tag) for tag in KEYS},
        training_steps=0,
        source_files=FILES,
        panel_sha256=PANEL,
        seed=92172026,
        scope=(
            "90 dev requests in five equally weighted domains. First 30 for identity versus "
            "archived CPU scores. Primary metrics only on the disjoint additional 60."
        ),
        primary=(
            "request mean of token KL(NativeB || variant) over the complete vocabulary at "
            "teacher-forced answer positions. Pair equal-budget Protect and ProtectFlip; "
            "compare Protect with B."
        ),
        secondary=(
            "CE, non-stop KL, target top-1, and top-1 agreement with NativeB. 10000 "
            "stratified paired resamples at request level, pointwise 95% intervals."
        ),
        execution=(
            "All visits on the full route. Router is charged but inactive. Original BF16 is "
            "the only source for changes. Preserve all factors, norms, gates and biases. "
            "Decode every scheme to BF16 before inference."
        ),
        budget=LIMIT,
        tensor_bytes_with_router=totals,
        source_map_layers=DOWN16,
        inverted_layers=FLIP,
        configs={tag: job(tag, totals) for tag in KEYS},
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("export", type=Path)
    args = parser.parse_args()
    amounts = budget(
        *(header(args.folder / f"b17-{v}.safetensors")[1] for v in ("bf16", "packed", "router"))
    )
    print(amounts)
    print(write(args.export, specification(amounts)))
