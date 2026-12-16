"""CPU, CUDA reference, and optional compiled checks on a deliberately ragged shape."""

import pytest
from occ_distill.models.loop_partition import MATRIX, VECTOR
from occ_distill.models.shared_partition import PartitionedShared, tile, portable
from occ_distill.models.shared_corrections import SharedProjection, pack6, expand_reference

import torch


def inputs(n, k, device):
    g = torch.Generator().manual_seed(134)
    a = torch.randint(-127, 128, (n, k), generator=g, dtype=torch.int8)
    d = torch.randint(-31, 32, (2, n, k), generator=g, dtype=torch.int8)
    sc = torch.rand(3, n, k // 64, generator=g).bfloat16()
    sc[1, 0, :] = 0
    d[0, :, ::64] = 0
    d[1, :, 1::64] = 0
    return tuple(v.to(device) for v in (a, pack6(d), sc))


def test_all_code_pairs_both_depths():
    v = torch.arange(-31, 32, dtype=torch.int8)
    u = torch.cartesian_prod(v, v)
    u = torch.cat((u, torch.zeros(4096 - len(u), 2, dtype=torch.int8)))
    code = torch.stack((u, u.flip(0).flip(1))).view(2, 64, 128)
    a = torch.zeros(64, 128, dtype=torch.int8)
    s = torch.ones(3, 64, 2, dtype=torch.bfloat16)
    for depth in (1, 2):
        assert torch.equal(tile(a, pack6(code), s, depth), code[depth - 1].bfloat16())
    with pytest.raises(ValueError):
        tile(a, pack6(code), s, True)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("m", [1, 8, 32])
def test_ragged_lengths_and_all_splits(device, m):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    a, d, s = inputs(19, 2112, device)
    x = torch.randn(m, 1, 2112, dtype=torch.bfloat16, device=device)
    for depth in (0, 1, 2):
        w = expand_reference(a, d, s, depth)
        assert torch.equal(w, tile(a, d, s, depth))
        ref = x.float() @ w.float().T
        for layout in VECTOR if m == 1 else MATRIX:
            actual = portable(x, a, d, s, depth, layout)
            assert (ref - actual.float()).norm() / ref.norm() < 0.003
    with pytest.raises(ValueError):
        portable(x, a, d, s, 0, "legacy")


def wrapped(device):
    p = SharedProjection.__new__(SharedProjection)
    torch.nn.Module.__init__(p)
    for name, value in zip(("anchor", "delta", "steps"), inputs(19, 2112, device), strict=True):
        p.register_buffer(name, value)
    p.fused = True
    p.eval()
    return p, {(b, 19, 2112, 64): v for b, v in ((1, "row8"), (8, "n32s8"), (32, "n64s4"))}


def test_storage_identity_and_rejections():
    p, plan = wrapped("cpu")
    q = PartitionedShared(p, plan)
    assert list(q.state_dict()) == list(p.state_dict())
    assert all(v is getattr(p, k) for k, v in q.named_buffers())
    with pytest.raises(ValueError):
        PartitionedShared(p, dict.fromkeys(plan, "legacy"))
    with pytest.raises(ValueError):
        PartitionedShared(p.train(), plan)
    with pytest.raises(ValueError):
        q.train()(torch.empty(1, 1, 2112), depth=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@torch.inference_mode()
def test_compiled_identity_and_partitions():
    pytest.importorskip("triton")
    p, plan = wrapped("cuda")
    q = PartitionedShared(p, plan)
    assert len(q.verify(torch.Generator(device="cuda").manual_seed(11))) == 9
