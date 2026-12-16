import json
import hashlib

from occ_distill.runtime.events import ROOT
from occ_distill.evaluation.common import OUTPUT, progress, save_result
from occ_distill.evaluation.prompts import ruler_prompt


def run_ruler(engine, tokenizer, model_name):
    if (OUTPUT / model_name / "RULER.json").exists():
        return

    limits = {"niah_multikey_1": 128, "niah_multivalue": 128, "vt": 30, "cwe": 120}
    records = []

    for length in [4096, 16384, 32768]:
        for task, max_new in limits.items():
            path = ROOT / "data/evaluation/ruler" / str(length) / task / "test.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]

            for start in range(0, len(rows), 5):
                batch = rows[start : start + 5]
                prompts = [ruler_prompt(tokenizer, row) for row in batch]
                if any(len(ids) > length for ids in prompts):
                    raise ValueError(
                        f"RULER input exceeds its {length}-token limit including chat framing."
                    )
                outputs = engine.generate(
                    prompts, max_new, tokenizer.pad_token_id, {tokenizer.eos_token_id}
                )

                for row, prompt_ids, output in zip(batch, prompts, outputs, strict=False):
                    text = tokenizer.decode(output, skip_special_tokens=True)
                    score = sum(answer.lower() in text.lower() for answer in row["outputs"]) / len(
                        row["outputs"]
                    )
                    records.append(
                        dict(
                            id=f"{task}-{length}-{row['index']}",
                            task=task,
                            context_length=length,
                            prompt_tokens=len(prompt_ids),
                            prompt_sha256=hashlib.sha256(
                                json.dumps(prompt_ids).encode()
                            ).hexdigest(),
                            score=score,
                            response=text,
                            targets=row["outputs"],
                        )
                    )

                progress(f"{model_name}: RULER {len(records)}/120 examples")

    assert len(records) == 120
    save_result(
        model_name,
        "RULER",
        records,
        scoring="Official string_match_all per example, then mean across 120 examples",
        prompt_protocol=(
            "OCC instruct template with the official task answer prefix, "
            "leading prefix whitespace removed"
        ),
        length_protocol=(
            "Nominal generated lengths. Actual model input lengths, including "
            "chat framing, are saved per item."
        ),
    )
