from concurrent.futures import ThreadPoolExecutor

import pytest
from occ_distill.models.loop_delta import reference_expand
from occ_distill.models.loop_partition import (
    Layout,
    active,
    layouts,
    selected,
    permitted,
    scratch_bytes,
    portable_partition,
)

import torch


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")),
    ],
)
@pytest.mark.parametrize("batch", [1, 8, 32])
def test_nonuniform_shard_tails(batch, device):
    n, k = 31, 33 * 64
    torch.manual_seed(331)
    x = torch.randn(batch, 1, k, device=device).bfloat16()
    core = (torch.randn(n, k, device=device) * 0.014).bfloat16()
    codes = torch.randint(-127, 128, (n, k), device=device, dtype=torch.int8)
    scales = (torch.rand(n, k // 64, device=device) * 0.0004).bfloat16()
    dense = reference_expand(core, codes, scales, 64)
    expected = (x.double() @ dense.double().T).bfloat16().float()
    for name, layout in layouts(batch).items():
        assert permitted(batch, n, k, 64, name)
        value = portable_partition(x, core, codes, scales, 64, layout).float()
        assert (expected - value).norm() / expected.norm() < 0.002
        assert scratch_bytes(batch, n, layout) < core.numel() * 2
    with pytest.raises(ValueError):
        portable_partition(x, core, codes, scales, 64, Layout(32, 61, 1, 2))


def test_layout_selection_is_local_and_nonpersistent():
    key = (8, 2048, 2048, 64)
    assert active(*key) == "legacy"
    plan = {key: "n32s4"}
    with selected(plan):
        plan[key] = "native"
        assert active(*key) == "n32s4"
        with ThreadPoolExecutor(1) as pool:
            assert pool.submit(active, *key).result() == "legacy"
        with pytest.raises(KeyError):
            active(32, *key[1:])
        with pytest.raises(RuntimeError):
            with selected(plan):
                assert active(*key) == "native"
                raise RuntimeError("interrupt")
        assert active(*key) == "n32s4"
    assert active(*key) == "legacy"
    for plan in ({}, {key: "row1"}, {(8, 16, 128, 64): "n32s8"}, {(1, 16, 512, 32): "native"}):
        with pytest.raises(ValueError):
            with selected(plan):
                pass
    with pytest.raises(ValueError):
        layouts(16)
