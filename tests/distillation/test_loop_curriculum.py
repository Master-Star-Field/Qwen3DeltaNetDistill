import pytest
from occ_distill.data.loop_curriculum import SETS, LONG_SPECS, MATH_SPECS, example
from occ_distill.data.verify_curriculum import solve


@pytest.mark.parametrize("split", SETS)
def test_independent_solvers_all_families(split):
    for kind in ("math", "ordering", *LONG_SPECS):
        for i in range(len(MATH_SPECS) * 2):
            row = example(split, kind, i, 73011)
            assert solve(kind, row["family"], row["prompt"]) == row["target"]
            expected = row["target"] if isinstance(row["target"], list) else [row["target"]]
            assert row["solution"].endswith("#### " + ", ".join(expected))


def test_split_identity_sample_reproducibility():
    rows = [example(split, "ordered_ids", 6, 73011) for split in SETS]
    assert len({row["id"] for row in rows}) == len(SETS)
    assert rows[0] == example("train", "ordered_ids", 6, 73011)
    assert rows[0] != example("train", "ordered_ids", 6, 73012)
    with pytest.raises(ValueError):
        example("heldout_from_benchmark", "math", 2, 1)
