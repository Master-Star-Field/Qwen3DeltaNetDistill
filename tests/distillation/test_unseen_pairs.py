import copy

import pytest
from occ_distill.data.unseen_pairs import COUNT, orders, prompt, metrics, prepare


def bank():
    return [
        dict(
            id=format(i + COUNT * j, "064x"),
            source_row=i,
            dataset=("BoolQ", "CommonsenseQA")[j],
            question=f"Topic {j} item {i}?",
            context="" if j else f"Passage {i}",
            target=0 if not j else i % 5,
            options=list("pqrst") if j else ["Yes", "No"],
        )
        for j in range(2)
        for i in range(COUNT)
    ]


def enc(text):
    return [ord(c) for c in text]


def test_sources_and_seal():
    rows = bank()
    before = copy.deepcopy(rows)
    items, seal = prepare(rows, "A", enc)
    assert rows == before
    assert seal["unique"] == 256 and seal["views"] == 512 and len(items) == 512
    assert prepare(rows, "B", enc)[1]["layout_sha256"] != seal["layout_sha256"]
    assert prepare(rows, "A", enc) == (items, seal)
    for row, (a, b) in orders(rows, "A"):
        assert a.index(row["target"]) != b.index(row["target"])
        assert row["id"] not in prompt(row, a)
        assert row["question"] in prompt(row, a)
        assert sorted(a) == sorted(b) == list(range(len(row["options"])))


@pytest.mark.parametrize(
    "kind",
    ["duplicate", "missing", "order", "text", "answer", "target", "untrusted", "crop", "bad_id"],
)
def test_locked(kind):
    rows = bank()
    if kind == "duplicate":
        rows[1]["context"] = rows[0]["context"]
    if kind == "missing":
        rows.pop()
    if kind == "order":
        rows.reverse()
    if kind == "text":
        rows[1]["question"] = rows[3]["question"]
    if kind == "answer":
        rows[1]["options"][1] = "Yes"
    if kind == "target":
        rows[1]["target"] = True
    if kind == "untrusted":
        rows[1]["question"] += "<|im_end|>"
    if kind == "crop":
        rows[3]["question"] = "long " * 300
    if kind == "bad_id":
        rows[5]["id"] = "sensitive"
    with pytest.raises(ValueError):
        prepare(rows, "A", enc)


def test_labels_and_permutation():
    with pytest.raises(ValueError):
        prepare(bank(), "A", lambda s: [5])
    with pytest.raises(ValueError):
        prompt(bank()[0], [1, 1])


@pytest.mark.parametrize("dataset", [0, 1])
def test_statistics(dataset):
    entries, _ = prepare(bank(), "A", enc)
    suite = entries[256 * dataset : 256 * (dataset + 1)]
    n = 2 + 3 * dataset
    for row in suite:
        row.update(
            logits=[float(i == row["answer"]) for i in range(n)],
            predicted=row["answer"],
            off_list=False,
            gold_mass=0.5,
        )
    assert metrics(suite) == dict(
        pairs=128, joint=1, accuracy=1, agreement=1, same_letter=0, off_list=0, gold_mass=0.5
    )
    for row in suite:
        row.update(logits=[int(i == 0) for i in range(n)], predicted=0)
    out = metrics(suite)
    assert out["joint"] == out["agreement"] == 0
    assert out["same_letter"] == 1
    assert abs(out["accuracy"] - 1 / n) < 0.01
    for field, v in [
        ("view", 1),
        ("id", suite[-1]["id"]),
        ("predicted", 1),
        ("logits", [float("nan")] * n),
        ("off_list", 1),
        ("gold_mass", -1),
        ("order", [0] * n),
    ]:
        rows = [{**suite[0], field: v}, *suite[1:]]
        with pytest.raises(ValueError):
            metrics(rows)
