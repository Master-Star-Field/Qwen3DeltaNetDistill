import pytest
from occ_distill.data.unseen_pairs import COUNT
from occ_distill.evaluation.unseen_probe import (
    MODES,
    INPUT_SHA,
    SOURCE_SHA,
    validate,
    observations,
    suite_scores,
)

import torch


def corpus(k=2):
    rows = []
    for i in range(COUNT):
        first = list(range(k))
        for j, order in enumerate([first, [first[-1]] + first[:-1]]):
            rows.append(
                dict(
                    dataset="BoolQ" if k == 2 else "CommonsenseQA",
                    id=f"{i}",
                    view=j,
                    order=order,
                    answer=order.index(i % k),
                    ids=[50 + i, j, 30],
                )
            )
    return rows


class Model:
    def __init__(self, width, device="cpu"):
        self.calls = []
        self.device = device
        self.width = width

    def prefill(self, ids, max_new, pad_id):
        assert len(ids) == 16 and max_new == 1 and pad_id == 12
        self.calls.append(ids)
        logits = torch.zeros(len(ids), 64, device=self.device)
        for i, (ref, view, _) in enumerate(ids):
            logits[i, 1 + (ref - 50 + view) % self.width] = 3
            if (ref - 50) % 2:
                logits[i, 8] = 5
        return logits


@pytest.mark.parametrize("width", [2, 5])
def test_scores_and_matching(width):
    engine = Model(width)
    rows = corpus(width)
    result = suite_scores(engine, rows, [1, 2, 3, 4, 5], 12, 16)
    assert len(engine.calls) == 16
    assert result["scores"]["joint"] == result["scores"]["accuracy"] == 1
    assert result["scores"]["off_list"] == 0.5
    assert result["scores"]["same_letter"] == 0
    assert not any("ids" in q for q in result["records"])
    assert [r["predicted"] for r in result["records"]] == [q["answer"] for q in rows]
    for i in range(8):
        assert [x[0] for x in engine.calls[i]] == [x[0] for x in engine.calls[i + 8]]


def test_no_label_leak():
    rows = corpus(5)
    logits = torch.zeros(256, 6)
    labels = list(range(1, 6))
    first = observations(logits, rows, labels)
    second = observations(logits, [dict(q, answer=(q["answer"] + 2) % 5) for q in rows], labels)
    assert [q["predicted"] for q in first] == [r["predicted"] for r in second] == [0] * 256
    assert all(r["off_list"] for r in first)


@pytest.mark.parametrize("change", ["nan", "size", "duplicate", "labels", "views"])
def test_observation_guards(change):
    rows = corpus()
    x = torch.zeros(256, 16)
    labels = [1, 2, 3, 4, 5]
    if change == "nan":
        x[0, -1] = float("nan")
    if change == "size":
        x = x[:-1]
    if change == "duplicate":
        labels[0] = labels[1]
    if change == "labels":
        labels[0] = 18
    if change == "views":
        rows[-1]["order"] = [0, 1, 2]
    with pytest.raises(ValueError):
        observations(x, rows, labels)


def test_separate_exam():
    config = dict(
        active_groups=list(range(8)),
        seed=2926,
        controls=MODES,
        models={
            "OCC": None,
            "Loop": {
                "training.pt": SOURCE_SHA,
                "folder": "annekov_sid_noise_test_26/checkpoints/candidate-256",
            },
        },
        unseen=dict(arm="A", batch=16, file_sha256=INPUT_SHA, views=512, unique=256, tokens=62264),
    )
    validate(config)
    for k, v in [("arm", "B"), ("unique", 255), ("tokens", 0), ("file_sha256", "unknown")]:
        with pytest.raises(ValueError):
            validate(dict(config, unseen=dict(config["unseen"], **{k: v})))
    with pytest.raises(ValueError):
        validate(dict(config, controls={}))
    with pytest.raises(ValueError):
        suite_scores(Model(5), corpus(5)[:-2], [1, 2, 3, 4, 5], 12, 16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA check")
def test_choice_logit_parity_cuda():
    v = [suite_scores(Model(5, d), corpus(5), [1, 2, 3, 4, 5], 12, 16) for d in ["cpu", "cuda"]]
    for a, b in zip(v[0]["records"], v[1]["records"], strict=True):
        assert a["predicted"] == b["predicted"] and a["off_list"] == b["off_list"]
        assert abs(a["gold_mass"] - b["gold_mass"]) < 1e-6
