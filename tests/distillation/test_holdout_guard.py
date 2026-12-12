import json

import pytest
from occ_distill.runtime.io import sha256
from occ_distill.data.holdout_guard import (
    HoldoutIndex,
    examples,
    validate_rows,
    tiny_fingerprint,
)


def test_scans_all_roles_short_embedded_numbers_and_edited_documents():
    index = HoldoutIndex(
        {
            ("a/test", "1"): "Does the blue moon sing?",
            ("b/test", "2"): "Sushi club.",
            ("c/test", "3"): "Once 25 tiny birds fly south, how many of 33 stay behind?",
            ("d/demo", "4"): "The first part of the rule says every boat is blue on arrival",
        },
        [("RULER", "The three green cars in Vermont all carry the blue and red ribbons")],
    )
    assert index.scan("assistant\nHe asked, does the blue moon sing? Yes.") == ["a/test/template"]
    assert index.scan("the sushi CLUB!") == ["b/test/short"]
    assert index.scan("Once 81 tiny birds fly south, how many of 802 stay behind?") == [
        "c/test/template"
    ]
    assert index.scan("The first part of the rule says every boat is gray on arrival") == [
        "d/demo/near"
    ]
    assert index.scan(
        "prefix the three green cars in vermont all carry the blue and red ribbons"
    ) == ["RULER/13gram"]
    assert not index.scan("Unrelated independent material with other words.")


def test_demonstrations_include_built_in_mmlu_and_gsm8k():
    context = "header\n\n" + "A stem?\nA. first\nB. second\nAnswer: A\n\n" * 5 + "new\n\nitem"
    assert examples("tinyMMLU", context) == ["A stem?"] * 5
    context = "Question: What is this?\nAnswer: an example\n\n" * 5 + "Question: New item"
    assert examples("tinyGSM8k", context) == ["What is this?"] * 5
    with pytest.raises(ValueError):
        examples("tinyArc", "too few examples")


def test_holdout_binds_rendered_inputs_and_ignores_predictions():
    rows = [
        {"id": i, "details": {"doc": {"q": i}, "arguments": [["context", "label"]]}}
        for i in range(100)
    ]
    original = tiny_fingerprint(rows)
    rows[0]["details"]["resps"] = ["ignored"]
    rows[0]["score"] = -1
    assert tiny_fingerprint(rows[::-1]) == original
    rows[0]["details"]["arguments"][0][0] = "changed demo"
    assert tiny_fingerprint(rows) != original
    with pytest.raises(ValueError):
        tiny_fingerprint(rows[:-1])


def test_identity_and_sha_are_checked_before_learning(tmp_path):
    specs = {}
    for split, tokens in (("train", [3, 5]), ("validation", [5, 6])):
        row = dict(ids=tokens, assistant=[0, 1], record_id=split, family="same-family")
        path = tmp_path / (split + ".jsonl")
        path.write_text(json.dumps(row), encoding="utf-8")
        specs[split] = {"tokens": 2, "records": 1, "sha256": sha256(path)}
    with pytest.raises(ValueError, match="Repeated record"):
        validate_rows(tmp_path, {"splits": specs})
    (tmp_path / "train.jsonl").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="Changed train"):
        validate_rows(tmp_path, {"splits": specs})
