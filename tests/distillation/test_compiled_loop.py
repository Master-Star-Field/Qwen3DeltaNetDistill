from importlib.util import find_spec

import pytest
from occ_distill.models.loop_delta import LoopLinear
from occ_distill.models.loop_compiled import CompiledProjection, project, fit_visits, materialize
from occ_distill.models.loop_partition import layouts, permitted, portable_partition

import torch


def sample(m=129, k=320, seed=461, device="cpu"):
    rng = torch.Generator(device=device).manual_seed(seed)
    layer = torch.nn.Linear(k, m, bias=False, device=device, dtype=torch.bfloat16)
    p = LoopLinear(layer, 64, trainable=False)
    p.initialize(
        [
            torch.randn(m, k, device=device, dtype=torch.bfloat16, generator=rng) * 0.1
            for _ in range(3)
        ],
        1,
    )
    p.fused = False
    return p.eval()


@pytest.mark.parametrize("kind", ["independent", "duplicates", "zero", "outliers"])
def test_compiled_format(kind):
    p = sample()
    if kind == "duplicates":
        p.codes.zero_()
    elif kind == "zero":
        p.codes.zero_()
        p.weight.zero_()
    elif kind == "outliers":
        p.weight[::2, 0] = 100
    before = {k: v.clone() for k, v in p.state_dict().items()}
    test = CompiledProjection(p)
    direct = CompiledProjection(p, search=False)
    source = torch.stack([p.effective(i) for i in range(3)])
    # An independent absmax construction over the three *effective* visits.
    target = source.view(3, -1, 64).float()
    step = (target.abs().amax((0, 2)) / 127).bfloat16()
    assert torch.equal(direct.step.flatten(), step)
    ref = (
        (target / step.float().clamp_min(1.0e-30)[None, :, None])
        .round()
        .clamp(-127, 127)
        .to(torch.int8)
    )
    assert torch.equal(direct.bank, ref.reshape_as(source))

    def error(proj):
        realized = torch.stack([proj.effective(i) for i in range(3)]).float().reshape_as(target)
        return (target - realized).square().sum((0, 2))

    assert (error(test) <= error(direct) + 1e-10).all()
    assert not list(test.parameters())
    assert set(test.state_dict()) == {"bank", "step"}
    assert all(torch.equal(v, p.state_dict()[k]) for k, v in before.items())

    def size(layer):
        return sum(v.numel() * v.element_size() for v in layer.state_dict().values())

    assert size(p) - size(test) == p.weight.numel() * 66 // 64
    hard = p.codes.eq(0).all(0)
    assert (test.bank[:, hard] == test.bank[0, hard]).all()
    assert torch.isfinite(test.step).all()
    if kind in {"zero", "duplicates"}:
        assert torch.equal(test.bank[0], test.bank[1]) and torch.equal(test.bank[0], test.bank[2])
    if kind == "zero":
        assert not test.bank.any()
    for i in range(3):
        x = torch.randn(2, 7, p.weight.shape[1], dtype=torch.bfloat16)
        assert torch.equal(test(x, depth=i), torch.nn.functional.linear(x, test.effective(i)))


def test_guards():
    p = sample(16)
    q = CompiledProjection(p)
    bad = torch.zeros(1, 1, 320, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        project(bad, q.bank[0], q.step, "native")
    for x in (bad.float(), bad.repeat(2, 1, 1), bad[:, :, :300], bad.repeat(1, 2, 1)):
        with pytest.raises(ValueError):
            project(x, q.bank[0], q.step, "native")
    plan = {1: "native", 8: "n32", 32: "n32"}
    q.install(plan)
    plan[8] = "outside"
    assert q.plan[8] == "n32"
    for plan in (
        {1: "native"},
        {1: "native", 8: "n32", 32: "row1"},
        {1: "legacy", 8: "native", 32: "native"},
    ):
        with pytest.raises(ValueError):
            q.install(plan)
    for i in (-1, 3, True, None):
        with pytest.raises(ValueError):
            q(bad, depth=i)
    with pytest.raises(ValueError):
        q(bad.requires_grad_(), depth=0)
    with pytest.raises(ValueError):
        fit_visits(p.weight, p.codes.float(), p.scales)
    with pytest.raises(ValueError):
        fit_visits(p.weight.float(), p.codes, p.scales)
    with pytest.raises(ValueError):
        fit_visits(p.weight, p.codes, p.scales[:1])
    with pytest.raises(ValueError):
        CompiledProjection(p.train())
    p.eval().codes[:, 0, :64].fill_(4)
    with pytest.raises(ValueError, match="hard tie"):
        CompiledProjection(p)
    p.scales[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        CompiledProjection(p)


@pytest.mark.parametrize("m", [1, 8, 32])
def test_row_shards_on_unaligned_tails(m):
    q = CompiledProjection(sample(43, 2112))
    z = torch.zeros_like(q.bank[0], dtype=torch.bfloat16)
    x = torch.randn(m, 1, z.shape[1], dtype=z.dtype)
    for key, spec in layouts(m).items():
        if not permitted(m, *z.shape, 64, key):
            continue
        for d in (0, 1, 2):
            a = portable_partition(x, z, q.bank[d], q.step, 64, spec)
            b = x.float() @ q.effective(d).float().T
            assert (a.float() - b).norm() < 0.003 * b.norm()


@pytest.mark.skipif(
    not torch.cuda.is_available() or find_spec("triton") is None, reason="CUDA Triton"
)
@torch.inference_mode()
def test_exact_gpu_expansion_and_projection():
    q = CompiledProjection(sample(43, 2112, device="cuda"), fused=True)
    for d in range(3):
        expected = materialize(q.bank[d], q.step)
        assert torch.equal(q.effective(d), expected)
        for b in (1, 8, 32):
            x = torch.randn(b, 1, 2112, dtype=torch.bfloat16, device="cuda")
            ref = torch.nn.functional.linear(x.float(), expected.float()).bfloat16().float()
            for name in ["native", *layouts(b)]:
                if not permitted(b, 43, 2112, 64, name):
                    continue
                actual = project(x, q.bank[d], q.step, name)
                assert (actual.float() - ref).norm() <= 0.002 * ref.norm()
