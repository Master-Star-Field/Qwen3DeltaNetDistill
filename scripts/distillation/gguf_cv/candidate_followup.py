"""Offline confirmation plan for the frozen Candidate B checkpoint. No scheduler access."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import candidate_plan as cp
import numpy as np
from layout import LIMIT, check
from tracking import sha, write

MANIFEST = "197cb262ae43dfa596af3d91f2b8914a026f0e01a19cea0920c3cd97c3b92124"
RELEASE = "23c34f37c801809474416a81be0adf9ea1010d6d0fe6efab6ec20418198482c0"
DOMAINS = ("fact", "format", "know", "math", "tool")
ARMS = (
    cp.NATIVE,
    cp.PACKED,
    "K6_attention",
    "K6_vocab_W8_attention",
    "V16",
    "V16_Out16",
    "V16_Out16_K6",
)
BASELINES = (None, cp.NATIVE, cp.PACKED, cp.PACKED, cp.PACKED, "V16", "V16_Out16")
QUERIES = 310
TARGETS = 74523
UNPADDED = 248078


def run_name(tag):
    return f"annenkov_cv_{33 + ARMS.index(tag)}"


def schedule(tag):
    check(tag in ARMS, "unregistered allocation")
    if tag in cp.KEYS:
        return cp.schedule(tag)
    mapping = cp.schedule("V16" if tag == "V16_Out16" else "K6_attention")
    for g in range(8):
        mapping[f"cells.{g}.projections.out_proj.weight"] = "BF16"
        mapping[f"attention.{g}.self_attn.v_proj.weight"] = "BF16"
    check(mapping.keys() == cp.schedule(cp.PACKED).keys(), "changed coverage")
    return mapping


def totals(weights, packed, router):
    previous = cp.budget(weights, packed, router)
    base = cp.schedule(cp.PACKED)
    values = {}
    for tag in ARMS:
        delta = 0
        for key, kind in schedule(tag).items():
            n = math.prod(weights[key]["shape"])
            delta += cp.bytes_for(kind, n) - cp.bytes_for(base[key], n)
        size = cp.BASE_SIZE + delta
        check(tag == cp.NATIVE or size <= LIMIT, "over budget")
        if tag in previous:
            check(size == previous[tag], "repeated allocation changed")
        values[tag] = size
    check(
        values["V16_Out16"] == 2737957940 and values["V16_Out16_K6"] == 2770725940,
        "combined budgets",
    )
    return values


def spans(r, tokens):
    check(len(tokens) == r["n"] and len(tokens) > 1 and r["a"], "empty or truncated example")
    check(hashlib.sha256(tokens.tobytes()).hexdigest() == r["sha"], "incorrect token hash")
    check(int(tokens.max()) < 248320, "invalid token")
    out = []
    prev = 1
    for a, b in r["a"]:
        check(prev <= a < b <= len(tokens) and tokens[b - 1] in (248044, 248046), "target span")
        out.extend(range(a - 1, b - 1))
        prev = b
    if "choice" in r:
        menu = r["choice"]
        options = menu["all"]
        check(
            len(set(options)) == len(options)
            and min(options) >= 0
            and max(options) < 248320
            and set(menu["positive"]) < set(options)
            and len(menu["positive"]) == 1
            and tokens[out[0] + 1] in menu["positive"]
            and len(r["a"]) == 1
            and r["verified"],
            "choice",
        )
    return out


def collect(archive, prior):
    folder = archive / "frozen"
    check(
        sha(archive / "release.json") == RELEASE and sha(prior) == cp.PANEL, "source or prior panel"
    )
    meta = folder / "manifest.json"
    check(
        sha(meta) == MANIFEST == (folder / "READY").read_text().strip(), "invalid frozen signature"
    )
    files = json.loads(meta.read_bytes())["files"]
    check(
        set(files) == {"tokens.bin", "units.jsonl"}
        and all(sha(folder / f) == v for f, v in files.items()),
        "frozen files",
    )
    old = json.loads(prior.read_bytes())
    indexed = {r["id"]: r for name in ("replay", "new") for r in old[name]}
    check(
        len(indexed) == 90 and len(old["replay"]) == 30 and len(old["new"]) == 60, "prior coverage"
    )
    tok = np.memmap(folder / "tokens.bin", mode="r", dtype="<u4")
    dev = []
    nondev = set()
    prefixes = set()
    with (folder / "units.jsonl").open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            if item["partition"] == "dev":
                check(len(item["rows"]) == 1, "one dev example per unit")
                dev.append((item["domain"], item["rows"][0]))
            else:
                for r in item["rows"]:
                    nondev.update(r["keys"])
                    s = r["offset"]
                    prefixes.add(hashlib.sha256(tok[s : s + r["a"][0][0]].tobytes()).digest())
    check(len(dev) == 560 and all(0 <= i < len(dev) for i in indexed), "unexpected dev partition")
    earlier = {k for i in indexed for k in dev[i][1]["keys"]}
    keep = []
    hashes = set()
    for i, (tag, r) in enumerate(dev):
        s = r["offset"]
        tokens = tok[s : s + r["n"]]
        positions = spans(r, tokens)
        prefix = hashlib.sha256(tokens[: positions[0] + 1].tobytes()).digest()
        check(r["sha"] in r["keys"] and not nondev.intersection(r["keys"]), "dev/nondev overlap")
        check(r["sha"] not in hashes and prefix not in prefixes, "duplicate record or first prompt")
        hashes.add(r["sha"])
        prefixes.add(prefix)
        if i in indexed:
            check(
                (tag, r["sha"], tokens.tolist(), positions)
                == tuple(indexed[i][k] for k in ("domain", "sha", "tokens", "positions")),
                "earlier row changed",
            )
        elif tag in DOMAINS:
            keep.append(
                dict(
                    id=i,
                    domain=tag,
                    sha=r["sha"],
                    tokens=tokens.tolist(),
                    positions=positions,
                    verified=r["verified"],
                    choice=r.get("choice"),
                    prior_key_overlap=bool(earlier.intersection(r["keys"])),
                )
            )
    check(Counter(r["domain"] for r in keep) == dict.fromkeys(DOMAINS, 62), "domain coverage")
    check(
        sum(len(r["tokens"]) - 1 for r in keep) == UNPADDED
        and max(len(r["tokens"]) for r in keep) == 3584
        and sum(len(r["positions"]) for r in keep) == TARGETS,
        "input coverage",
    )
    check(
        sum(r["prior_key_overlap"] for r in keep) == 56
        and sum(r["verified"] for r in keep) == 206
        and sum(r["choice"] is not None for r in keep) == 124,
        "subgroup drift",
    )
    return keep


def specification(sizes, panel_sha):
    check(set(sizes) == set(ARMS), "allocation set")
    configs = {}
    for tag, b in zip(ARMS, BASELINES, strict=True):
        check(tag == cp.NATIVE or sizes[tag] <= LIMIT, "allocation not eligible")
        configs[tag] = dict(
            name=run_name(tag),
            variant=tag,
            control=run_name(b) if b else None,
            reference=run_name(cp.NATIVE),
            panel_sha256=panel_sha,
            steps=QUERIES,
            positions=TARGETS,
            training_steps=0,
            seed=92172026,
            freeze=True,
            route="full",
            router_active=False,
            router_in_budget=True,
            budget=LIMIT,
            bytes=sizes[tag],
            eligible=sizes[tag] <= LIMIT,
            source_files=cp.FILES,
            allocation=schedule(tag),
        )
    return dict(
        configs=configs,
        release_sha256=RELEASE,
        frozen_sha256=MANIFEST,
        excluded_panel_sha256=cp.PANEL,
        panel_sha256=panel_sha,
        domains=dict.fromkeys(DOMAINS, 62),
        queries=QUERIES,
        positions=TARGETS,
        input_tokens=UNPADDED,
        quantized_tensor_limit=LIMIT,
        training_steps=0,
        primary="Request mean KL(NativeB || variant) over the full vocabulary at forced "
        "answer positions. "
        "Primary contrast V16_Out16 minus V16 isolates GDN output precision.",
        contrasts=[[tag, b] for tag, b in zip(ARMS[2:], BASELINES[2:], strict=True)],
        inference="Identical BF16 arithmetic with frozen weights, full 24 GDN visits, "
        "inactive router charged to payload.",
        uncertainty="10000 paired, domain-stratified request bootstrap replicates, seed 92172026. "
        "Report 95% pointwise and joint intervals across the five contrasts.",
        secondary="Forced CE, top-1 target hit and native agreement, "
        "content KL excluding both stop tokens. "
        "Restricted choice accuracy and NLL on 124 fact and know items.",
        sensitivity="Equal weight per domain. Repeat without format, "
        "without 56 rows sharing keys with the prior panel, "
        "and on the 206 rows marked verified. Use only represented domains in each subset.",
    )


def prepare(archive, prior, source, out):
    check(not out.exists(), "choose an unused destination")
    headers = []
    for stem in ("bf16", "packed", "router"):
        p = source / f"b17-{stem}.safetensors"
        check(sha(p) == cp.FILES[f"{stem}.safetensors"], "local source mismatch")
        headers.append(cp.header(p)[1])
    sizes = totals(*headers)
    panel = collect(archive, prior)
    out.mkdir(mode=0o700)
    panel_sha = write(out / "confirm-panel.json", panel)
    plan = specification(sizes, panel_sha)
    write(out / "confirm-plan.json", plan)
    for config in plan["configs"].values():
        write(out / (config["name"] + ".json"), config)
    signatures = {p.name: sha(p) for p in out.iterdir()}
    digest = write(out / "SHA256SUMS.json", signatures)
    check(all(sha(out / k) == v for k, v in signatures.items()), "export checksum mismatch")
    print("prepared offline", len(panel), panel_sha, digest, sizes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("archive", "prior", "source", "out"):
        parser.add_argument(key, type=Path)
    prepare(**vars(parser.parse_args()))
