import pytest
from occ_distill.evaluation.kv_prefix import Packed, pack

import torch


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("d", [64, 128, 256])
def test_direct_fill_equivalence(device, d, direct):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    seed = torch.Generator(device=device).manual_seed(4158)
    shape = (2, 3, 1024, d)
    arr = torch.randn((2, *shape), generator=seed, device=device, dtype=torch.bfloat16)
    arr[:, :, 1, :, 1] = 0
    arr[:, 1, 2, -64:, :] = 0
    p = pack(*arr.unbind())
    for n in (64, 128, 448, 1024):
        for extra in (0, 9, 256):
            old = p.decode(0, n)
            new = tuple(
                torch.full((2, 3, n + extra, d), -9.0, device=device, dtype=torch.bfloat16)
                for _ in old
            )
            p.decode_into(n, new, direct=direct)
            for x, y in zip(old, new, strict=True):
                assert torch.equal(x.view(torch.int16), y[:, :, :n].view(torch.int16))
                assert torch.all(y[:, :, n:] == -9.0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_all_signed_codes(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x = torch.arange(-128, 128, dtype=torch.int8, device=device)
    e = torch.arange(-100, 100, device=device, dtype=torch.float32)
    w = (torch.exp2(e) * (1 + torch.remainder(e, 127) / 128)).bfloat16()
    a = x.view(1, 1, 1, -1).expand(1, 1, 200 * 64, 256).contiguous()
    b = w.view(1, 1, -1, 1).expand(1, 1, 200, 256).contiguous()
    c = w.view(1, 1, -1, 1, 1).expand(1, 1, 200, 64, 4).reshape(1, 1, -1, 4).contiguous()
    p = Packed(a, a, b, c)
    ref = p.decode(0, 200 * 64)
    for direct in (True, False):
        out = tuple(torch.empty_like(v) for v in ref)
        p.decode_into(200 * 64, out, direct=direct)
        for truth, value in zip(ref, out, strict=True):
            assert torch.equal(truth.view(torch.int16), value.view(torch.int16))


def test_incomplete_or_incompatible_buffers():
    a = torch.zeros(1, 1, 128, 64, dtype=torch.bfloat16)
    p = pack(a, a)
    for n in (0, 1, -64, 192, 64.0):
        with pytest.raises(ValueError):
            p.decode_into(n, (a.clone(), a.clone()))
    for bad in (
        (a, a),
        (a, a.float()),
        (a, a[:, :, :32]),
        (a,),
        (a, a[:, :, :64]),
        (a.transpose(2, 3), a.transpose(2, 3).clone()),
    ):
        with pytest.raises(ValueError):
            p.decode_into(64, bad)
