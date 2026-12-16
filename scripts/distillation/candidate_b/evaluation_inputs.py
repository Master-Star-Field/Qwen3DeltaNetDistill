"""Local staging only: bind the previous OCC inputs, scoring keys and reference panel."""

import argparse
import shutil
import tempfile
from pathlib import Path

from records import DEFAULT, one

from occ_distill.candidate_b.metrics import (
    PRIMARY,
    TINY_TASKS,
    TOKEN_LIMITS,
    N,
    checked,
    decision,
    select_matrix,
    strict_answer,
)
from occ_distill.candidate_b.protocol import fingerprint, read, sha
from occ_distill.data.unseen_pairs import validate
from occ_distill.evaluation.matrix_metrics import stamp

MATRIX = {
    "assets.json": "10c7e84e10f53b77e515392a93d42274ba2375340d54c1e03a6cc98680adc6e4",
    "matrix-inputs.json": "b9b2ed976f4ad5742745bfc9726852b70115a6c3ff23a9a3ef32dab0e2486ca9",
    "matrix-rubric.json": "5b77d8d27dae82ce94ebf4ba188f41c3a16d85464e4a9d37714f77a5e4f76daa",
    "search-cases-encoded.json": "48d30deafbd51e8fe54ece0131d96924bbea363eac59487489136148d91d7f5a",
}
PROTOCOL_SHA = "ee2d9b95ba7a238e2a6d155da7dd927475d0fc75d253c63790394ebd174a9823"
TRANSFER_SHA = "fd3f33d44cacce4977af66cda793148705eeea254a898eed48499c6bab5b601d"


def tiny_item(k, row):
    details = row["details"]
    doc = details["doc"]
    args = details["arguments"]
    item = {"id": row["id"], "arguments": args, "prompt_sha256": stamp(args)}
    if k == "tinyGSM8k":
        item["answer"] = strict_answer(doc["answer"])
        if (
            not item["answer"]
            or len(args) != 1
            or args[0][1]["until"] != ["Question:", "</s>", "<|im_end|>"]
        ):
            raise ValueError("unexpected tiny GSM8K framing")
    elif k == "tinyTruthfulQA":
        labels = doc["mc2_targets"]["labels"]
        if len(labels) != len(args) or not any(labels) or all(labels):
            raise ValueError("unexpected MC2 mask")
        item["positive"] = [i for i, x in enumerate(labels) if x]
    else:
        if k == "tinyArc":
            lengths = list(map(len, doc["choices"]["text"]))
            answer = int(details["target"])
        elif k == "tinyHellaswag":
            lengths = list(map(len, doc["choices"]))
            answer = doc["gold"]
        elif k == "tinyMMLU":
            lengths = [1] * len(args)
            answer = doc["answer"]
        elif k == "tinyWinogrande":
            before = doc["sentence"].split("_")[0]
            lengths = [len(before + doc[f"option{j}"]) for j in (1, 2)]
            answer = int(doc["answer"]) - 1
        else:
            raise KeyError(k)
        if len(lengths) != len(args) or not min(lengths) or not 0 <= int(answer) < len(lengths):
            raise ValueError("invalid target or normalization")
        item.update(target=int(answer), lengths=lengths)
    return item


def validate_archived_answers(name, inputs, records):
    """Replay the archived scores before accepting them as a paired baseline."""
    for item, row in zip(inputs, records, strict=True):
        details = row["details"]
        if name == "tinyGSM8k":
            score = float(strict_answer(details["resps"][0][0]) == item["answer"])
        else:
            log_sums = [response[0] for response in details["filtered_resps"]]
            if len(log_sums) != len(item["arguments"]):
                raise ValueError(f"archived option count changed for {name}")
            score = decision(item, log_sums)
        if item["id"] != row["id"] or not abs(score - float(row["score"])) <= 1e-7:
            raise ValueError(f"archived score mismatch for {name} {item['id']}")


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((one(obj) + "\n").encode())


def stage(out, root, external, plan):
    parent = root.parent
    if sha(external) != PROTOCOL_SHA:
        raise ValueError("wrong external measurement configuration")
    protocol = read(external)
    quality = protocol["quality"]
    ref = read(plan)["targets"]
    if ref["reference"] != "GGUF-Q4_K_M" or set(ref["external_scores"]) != set(PRIMARY):
        raise ValueError("wrong comparison protocol")
    scores = {k: float(row[ref["reference"]]) for k, row in ref["external_scores"].items()}
    write(
        out / "external.json",
        dict(
            scores=scores,
            source_config=PROTOCOL_SHA,
            archive_digests=quality["tiny_input_archives_sha256"],
            kind="rounded_table_only",
        ),
    )
    base = parent / "report-evidence/quant-answers-77-79"

    def job(j):
        return base / f"annekov_sid_noise_test_{j}/runs"

    def pinned(f, target, digest):
        if sha(f) != digest:
            raise ValueError(f"unexpected {target} source")
        dest = out / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)

    for k, v in quality["ruler_files"].items():
        pinned(parent / "data-audit-v2/base/evaluation" / k, k, v)
    pinned(parent / "transfer-unseen/C/unseen.json", "transfer.json", TRANSFER_SHA)
    validate(read(out / "transfer.json"), "C")
    for k, v in MATRIX.items():
        pinned(parent / "large-evaluation" / k, k, v)
    cases = read(out / "matrix-inputs.json")
    rubric = read(out / "matrix-rubric.json")
    if set(cases) != set(rubric) or any(
        x["id"] != uid or "target" in x or "solution" in x for uid, x in cases.items()
    ):
        raise ValueError("mismatched blind inputs")
    result = {}
    signatures = {}
    for k in TINY_TASKS:
        records = read(job(77) / "evaluation/OCC" / (k + ".json"))["records"]
        prior = read(
            parent
            / "report-evidence/job5/annekov_sid_noise_test_5/runs/evaluation/OCC"
            / (k + ".json")
        )["records"]
        inputs = [tiny_item(k, r) for r in records]
        if inputs != [tiny_item(k, r) for r in prior]:
            raise ValueError("tiny request drift across internal runs")
        validate_archived_answers(k, inputs, records)
        signatures[k] = fingerprint(inputs)
        write(out / "tiny" / (k + ".json"), inputs)
        result[k] = [
            dict(id=r["id"], score=r["score"], prompt_sha256=x["prompt_sha256"])
            for r, x in zip(records, inputs, strict=True)
        ]
    result["RULER"] = read(job(77) / "evaluation/OCC/RULER.json")["records"]
    kinds = {
        k: read(job(78 if k in ("gsm8k", "math") else 79) / f"probe-scores-OCC-{k}.json")
        for k in TOKEN_LIMITS
    }
    result.update(select_matrix(kinds, rubric))
    result["BrowseComp-Plus"] = read(job(79) / "probe-scores-OCC-search.json")
    baseline = {}
    for k in N:
        rows = result[k]
        checked(k, rows)
        if k in PRIMARY and {str(r["id"]) for r in rows} != set(
            map(str, quality["benchmarks"][k]["ids"])
        ):
            raise ValueError(f"external ID mismatch {k}")
        baseline[k] = [
            {s: r[s] for s in ("id", "cluster", "scenario", "score", "prompt_sha256") if s in r}
            for r in rows
        ]
    write(out / "baseline.json", baseline)
    files = {p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    write(
        out / "panel.json",
        dict(
            files=files,
            sizes=N,
            tiny=signatures,
            tokenizer=protocol["tokenization"]["file_sha256"],
            external=PROTOCOL_SHA,
        ),
    )
    (out / "READY").write_bytes((sha(out / "panel.json") + "\n").encode())
    print(
        "Bound internal archived prompts and external ID sets",
        len(N),
        len(PRIMARY),
        sha(out / "panel.json"),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--plan", type=Path, default=Path("../reports/OCC-plan-ABC-20261216.json"))
    args = p.parse_args()
    out = args.root / "evaluation"
    if out.exists():
        raise FileExistsError(out)
    tmp = Path(tempfile.mkdtemp(dir=args.root, prefix="controls-"))
    try:
        stage(tmp, args.root, args.protocol, args.plan)
        tmp.rename(out)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
