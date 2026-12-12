"""Select short supervised examples from a sealed corpus, separated from policy data."""

import json
import random
from collections import Counter, defaultdict

from occ_distill.runtime.io import sha256
from occ_distill.data.holdout_guard import digest
from occ_distill.data.loop_curriculum import SETS, MATH_SPECS
from occ_distill.data.verify_curriculum import solve

USER = "<|im_start|>user\n"
START = "<|im_end|>\n<|im_start|>assistant\n"
NO_THINK = "<think>\n\n</think>\n\n"
STOP = "<|im_end|>\n"


def supervised(row, tokenizer, split, limit):
    """Keep the supplied answer. Exclude the whole sampler prefix, score EOS once."""
    if split not in ("train", "validation"):
        raise ValueError("Invalid supervised split")
    kind, family = row["recovery_domain"], row["task_family"]
    allowed = MATH_SPECS[:12] if split == "train" else MATH_SPECS[12:14]
    if (kind != "math" or family not in allowed) and (
        kind != "ordering" or family != "order_people"
    ):
        raise ValueError("Invalid supervised family")
    text = tokenizer.decode(row["ids"], skip_special_tokens=False)
    if not text.startswith(USER) or not text.endswith(STOP) or digest(text) != row["content_hash"]:
        raise ValueError("Corrupt example")
    question, answer = text[len(USER) : -len(STOP)].split(START + NO_THINK)
    if not question.startswith(SETS[split][0].capitalize() + ".\n"):
        raise ValueError("Invalid supervised split header")
    if row["record_id"] != digest(question):
        raise ValueError("Mismatched question")
    trace, sep, final = answer.rpartition("\n#### ")
    if not trace or not sep or final != solve(kind, family, question):
        raise ValueError("Unverified solution")
    prefix = USER + question + START
    pos = len(prefix + NO_THINK)
    final_start = pos + len(trace + sep)
    encoded = tokenizer.encode(text, add_special_tokens=False)
    if (
        encoded.ids != row["ids"]
        or len(encoded.ids) > limit
        or row["assistant"] != [int(len(prefix) <= a < len(text) - 1) for a, _ in encoded.offsets]
    ):
        raise ValueError("Encoding, length or original assistant mask changed")
    # 0 = prefix/pad, 1 = prose + marker + EOS, 2 = digits in calculations,
    # 3 = verified final answer. The digit bonus excludes copied final answers.
    spans = []
    end = len(text) - len(STOP)
    for a, b in encoded.offsets:
        if a < pos or a == len(text) - 1:
            role = 0
        elif b > final_start and a < end:
            role = 3
        elif a < pos + len(trace) and text[a:b].strip().isdigit():
            role = 2
        else:
            role = 1
        spans.append(role)
    cut = next(i for i, role in enumerate(spans) if role)
    if (
        tokenizer.encode(prefix + NO_THINK, add_special_tokens=False).ids != encoded.ids[:cut]
        or tokenizer.decode(
            [j for j, k in zip(encoded.ids, spans, strict=True) if k == 3],
            skip_special_tokens=False,
        ).strip()
        != final
        or spans[-2:] != [1, 0]
        or 0 in spans[cut:-1]
        or (kind == "math" and 2 not in spans)
    ):
        raise ValueError("Invalid response boundary")
    return dict(
        id=row["record_id"], split=split, family=family, ids=encoded.ids[:-1], roles=spans[:-1]
    )


def select(folder, manifest, tokenizer, policy, cfg):
    """Deterministic single pass through the selected examples. No benchmark inputs."""
    if set(policy) != {"policy", "policy_dev"}:
        raise ValueError("Missing excluded policy prompts")
    seen = {r["id"] for subset in policy.values() for r in subset}
    rng = random.Random(cfg["seed"])
    out = {}
    for split in ("train", "validation"):
        by_family = defaultdict(list)
        path = folder / (split + ".jsonl")
        if sha256(path) != manifest["splits"][split]["sha256"]:
            raise ValueError("Supervised split not sealed")
        with path.open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                if record["recovery_domain"] not in ("math", "ordering"):
                    continue
                if record["record_id"] in seen:
                    raise ValueError("Duplicate or excluded prompt")
                seen.add(record["record_id"])
                by_family[record["task_family"]].append(record)
        wanted = MATH_SPECS[:12] if split == "train" else MATH_SPECS[12:14]
        if set(by_family) != {*wanted, "order_people"}:
            raise ValueError("Incomplete family coverage")
        rows = []
        for family in sorted(by_family):
            group = by_family[family]
            if split == "train":
                group = rng.sample(
                    group, cfg["ordering"] if family == "order_people" else cfg["each_math"]
                )
            rows.extend(supervised(r, tokenizer, split, cfg["padded_tokens"]) for r in group)
        if split == "train":
            rng.shuffle(rows)
        out[split] = rows
    if (
        len(out["train"]) != cfg["steps"] * cfg["batch"]
        or len(out["validation"]) != cfg["validation"]
    ):
        raise ValueError("Unexpected supervised schedule")
    return out


def describe(rows):
    return {
        split: {
            "ids": [r["id"] for r in subset],
            "families": dict(Counter(r["family"] for r in subset)),
            "sequences": len(subset),
            "tokens": sum(len(r["ids"]) for r in subset),
            "roles": dict(Counter(str(i) for r in subset for i in r["roles"])),
            "plan_sha256": digest(subset),
        }
        for split, subset in rows.items()
    }
