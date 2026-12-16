from copy import deepcopy

import pytest
from occ_distill.models.loop_delta import LoopLinear, LoopDeltaDecoder, reference_expand
from occ_distill.models.loop_core_int8 import PackedCore, compress

import torch


def sample(group=64, device="cpu"):
    torch.manual_seed(10124)
    f = torch.nn.Linear(group * 2, 139, bias=False, dtype=torch.bfloat16, device=device)
    x = LoopLinear(f, group, trainable=False)
    weights = [torch.randn_like(f.weight) * 0.02 for _ in range(3)]
    # Hard-tied coordinates are initialized to the three-way mean.
    for w in weights:
        w[0].zero_()
    x.initialize(weights, 1)
    return x.eval()


def check(group, device):
    old = sample(group, device)
    naive = PackedCore(old, joint=False)
    better = PackedCore(old, joint=True)
    w = old.weight
    naive_loss = 0
    better_loss = 0
    for i in range(3):
        expect = w if not i else reference_expand(w, old.codes[i - 1], old.scales[i - 1], group)
        u = naive.effective(i)
        v = better.effective(i)
        naive_loss = naive_loss + (expect.float() - u.float()).square()
        better_loss = better_loss + (expect.float() - v.float()).square()
        assert v.dtype == torch.bfloat16 and torch.isfinite(v).all()
        assert torch.equal(
            (w.reshape(-1, group).float().abs().amax(1) / 127).bfloat16(), naive.step.flatten()
        )

    def dim(t):
        return t.reshape(-1, group).sum(1)

    assert (dim(better_loss) <= dim(naive_loss) + 1e-12).all()
    assert better_loss.sum() < naive_loss.sum()
    assert torch.equal(better.core[0], torch.zeros_like(better.core[0]))
    assert (
        better.codes.data_ptr() == old.codes.data_ptr()
        and better.scales.data_ptr() == old.scales.data_ptr()
    )
    common = better.codes.eq(0).all(dim=0)
    assert common.sum() >= w.numel() // group
    for i in (1, 2):
        assert torch.equal(better.effective(i)[common], better.effective(0)[common])
    assert not list(better.parameters())
    serialized = deepcopy(naive)
    serialized.load_state_dict(better.state_dict())
    x = torch.randn(1, 2, group * 2, device=device, dtype=torch.bfloat16)
    for i in range(3):
        assert torch.equal(better(x, depth=i), serialized(x, depth=i))


@pytest.mark.parametrize("group", [16, 32, 64, 128])
def test_never_worse_per_group_and_ties_preserved(group):
    check(group, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
def test_cuda_reference():
    check(64, "cuda")


def test_whole_assembly_no_teacher_memory():
    m = LoopDeltaDecoder.__new__(LoopDeltaDecoder)
    torch.nn.Module.__init__(m)
    m.schedule = (0, 1, 2)
    m.layer_idx = 12
    m.projections = torch.nn.ModuleDict({str(i): sample() for i in range(6)})
    m.requires_grad_(False)
    with pytest.raises(ValueError):
        compress(m)
    m.eval()

    def size():
        return sum(t.numel() * t.element_size() for t in m.state_dict().values())

    start = size()
    summary = compress(m)
    assert len(summary) == 6 and start - size() == sum(x["saved"] for x in summary)
    with pytest.raises(ValueError):
        compress(m)


def test_refuse_training_and_invalid_values():
    old = sample()
    with pytest.raises(ValueError):
        PackedCore(old.train())
    old.eval().requires_grad_(True)
    with pytest.raises(ValueError):
        PackedCore(old)
    old.requires_grad_(False)
    new = PackedCore(old)
    with pytest.raises(ValueError):
        new.effective(-1)
    with pytest.raises(ValueError):
        new.effective(True)
    with pytest.raises(ValueError):
        new(torch.zeros(128, requires_grad=True), depth=2)
    old.weight[0, 0] = float("nan")
    with pytest.raises(ValueError):
        PackedCore(old)


def test_timing_uses_fresh_and_complete_comparisons():
    from occ_distill.evaluation.core_latency import plan

    pool = list(range(66000))
    cases = list(plan(pool))
    assert len(cases) == 14
    assert {(length, batch) for length, batch, _, count, n in cases if count == 256 and n == 3} == {
        (length, b) for length in [512, 4096, 16384, 32768] for b in [1, 8, 32]
    }
    assert [length for length, b, _, count, n in cases if count == 2048 and n == 1 and b == 1] == [
        4096,
        32768,
    ]
    for length, batch, rows, _, _ in cases:
        assert len(rows) == batch and all(
            row == pool[i * 1000 : i * 1000 + length] for i, row in enumerate(rows)
        )
    with pytest.raises(ValueError):
        list(plan(pool[:60000]))
