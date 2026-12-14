from pathlib import Path

from occ_distill.training import ffn_recovery as f


def test_protocol_and_sizes():
    assert (
        f.PLAN == f.study.base.read(Path("configs/distillation/ffn_recovery.json"))["ffn_recovery"]
    )
    assert f.fmt.expected_bytes(256, 0) == 2735634720
    for mode, r in f.PLAN["ranks"].items():
        assert f.fmt.expected_bytes(256, f.sf.size(mode, r)) <= f.fmt.LIMIT
