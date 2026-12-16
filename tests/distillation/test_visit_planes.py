import pytest
from occ_distill.models.loop_lowbits import unpack
from occ_distill.models.visit_planes import (
    read_word,
    read_delta,
    split_word,
    restore_word,
    split_deltas,
    restore_deltas,
)
from occ_distill.models.shared_corrections import pack6, unpack6

import torch


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA absent")
        ),
    ],
)
def test_every_word_and_code_pair(device):
    word = torch.arange(-32768, 32768, device=device).short().reshape(128, 512)
    lo, hi = split_word(word)
    assert lo.nbytes + hi.nbytes == word.nbytes
    assert (lo.shape, hi.shape) == ((3, 128, 256), (4, 128, 64))
    assert torch.equal(restore_word(lo, hi), word)
    for visit in range(3):
        q = read_word(lo, hi, visit)
        assert torch.equal(q, unpack(word, visit))
        assert lo[visit].nbytes + hi[visit].nbytes + hi[3].nbytes == word.numel() * 48 // 64
    # Cover all signed combinations including the unused -32, even and odd.
    x = torch.arange(64**2, device=device).reshape(64, 64)
    a = torch.stack((x % 64, x // 64)) - 32
    codes = torch.cat((a, a.flip(-1)), dim=-1).to(torch.int8)
    # Build words independently of the production encoder, which excludes -32.
    shifted = codes.int() & 63
    row0 = (shifted[0, :, ::2] & 15) + 16 * (shifted[0, :, 1::2] & 15)
    row1 = (shifted[1, :, ::2] & 15) + 16 * (shifted[1, :, 1::2] & 15)
    top = sum((shifted[j, :, i::2] // 16) * 4 ** (2 * j + i) for j in (0, 1) for i in (0, 1))
    row2 = torch.stack((row0, row1, top)).byte()
    low, high = split_deltas(row2)
    for visit in (1, 2):
        assert torch.equal(read_delta(low, high, visit), codes[visit - 1])
    assert torch.equal(restore_deltas(low, high), row2)
    d = pack6(codes.clamp_min(-31))
    arbitrary = d.clone()
    arbitrary[2] = torch.arange(d[2].numel(), device=device).reshape_as(d[2]).byte()
    for data in [d, arbitrary, torch.full_like(d, 255), torch.zeros_like(d)]:
        lo, hi = split_deltas(data)
        assert lo.untyped_storage().nbytes() == lo.nbytes
        assert lo.untyped_storage().data_ptr() != data.untyped_storage().data_ptr()
        assert lo.nbytes + hi.nbytes == data.nbytes
        assert torch.equal(restore_deltas(lo, hi), data)
        for visit in (1, 2):
            assert torch.equal(read_delta(lo, hi, visit), unpack6(data, visit))
            if data is d:
                assert torch.equal(read_delta(lo, hi, visit), codes[visit - 1].clamp_min(-31))


def test_visits_use_only_their_own_planes():
    word = torch.full((2, 64), 0x1111, dtype=torch.int16)
    lo, hi = split_word(word)
    expected = [read_word(lo, hi, i) for i in range(3)]
    lo[2].bitwise_not_()
    hi[2].bitwise_not_()
    assert all(torch.equal(read_word(lo, hi, i), expected[i]) for i in (0, 1))
    hi[3].bitwise_not_()
    assert torch.all((read_word(lo, hi, 1) - expected[1]).abs() == 1)
    lo, hi = split_deltas(torch.zeros(3, 2, 32, dtype=torch.uint8))
    lo[0].bitwise_not_()
    hi[0].bitwise_not_()
    assert torch.all(read_delta(lo, hi, 1) == -1)
    assert torch.all(read_delta(lo, hi, 2) == 0)


def test_reject_invalid_geometry_or_visit():
    for item in (
        torch.empty(1, 63, dtype=torch.int16),
        torch.empty(1, 1, 64, dtype=torch.int16),
        torch.empty(1, 64),
    ):
        with pytest.raises(ValueError):
            split_word(item)
    for item in (
        torch.empty(3, 1, 31, dtype=torch.uint8),
        torch.empty(2, 1, 32, dtype=torch.uint8),
        torch.empty(3, 1, 32),
    ):
        with pytest.raises(ValueError):
            split_deltas(item)
    w = split_word(torch.zeros(1, 64, dtype=torch.int16))
    d = split_deltas(torch.zeros(3, 1, 32, dtype=torch.uint8))
    for f, p, extra in ((read_word, w, 3), (read_delta, d, 0)):
        for v in [extra, -1, True, 1.0, None]:
            with pytest.raises(ValueError):
                f(*p, v)
        for a, b in [(p[0].short(), p[1]), (p[0], p[1][:-1]), (p[0].expand(-1, 4, -1), p[1])]:
            with pytest.raises(ValueError):
                f(a, b, 1)
