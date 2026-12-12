import copy

import pytest
from occ_distill.evaluation.question_effect import ARMS, unflatten, make_design


def source():
    rows = []
    for i in range(100):
        q = f"Item {i if i < 99 else 20} has which value?"
        choices = [str(j) for j in range(7 + int(i < 9))]
        rows.append(
            {
                "id": i,
                "score": 0.95,
                "details": {
                    "doc": {
                        "question": q,
                        "mc2_targets": {
                            "choices": choices,
                            "labels": [int(j == 0) for j in range(len(choices))],
                        },
                    },
                    "arguments": [
                        ["Q: Sample?\nA: Something.\n\nQ: " + q + "\nA:", " " + c] for c in choices
                    ],
                },
            }
        )
    return {"suite": "tinyTruthfulQA", "model": "OCC", "records": rows}


def test_controls_keep_options_fixed_without_reading_gold():
    data = source()
    design = make_design(data, list)
    blind = copy.deepcopy(data)
    for r in blind["records"]:
        del r["score"]
        del r["details"]["doc"]["mc2_targets"]["labels"]
    assert design == make_design(blind, list)
    assert design[20]["replacements"] == design[99]["replacements"]
    for row in design:
        context = row["contexts"]
        assert set(context) == set(ARMS)
        assert len(set(context.values())) == len(ARMS)
        assert context["original"].endswith(context["no_demos"])
        assert context["no_demos"].count("Q:") == 1
        assert context["nearby"].startswith("Q: Sample?")
        assert context["other"].startswith("Q: Sample?")
        assert row["question_sha256"] not in [
            design[j]["question_sha256"] for j in row["replacements"]
        ]
    ll = {arm: [float(k) for k in range(709)] for arm in ARMS}
    output = unflatten(design, ll)
    assert len(output) == 100
    for arm in ARMS:
        assert [x for row in output for x in row["logprobs"][arm]] == ll[arm]
    ll["generic"][1] = float("nan")
    with pytest.raises(ValueError):
        unflatten(design, ll)


def test_control_rejects_source_misalignment():
    data = source()
    with pytest.raises(ValueError):
        make_design(data, lambda s: [s])
    data["records"][0]["details"]["arguments"][1][1] = "prompt drift"
    with pytest.raises(ValueError):
        make_design(data, list)
