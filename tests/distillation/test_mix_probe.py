"""Independent residual checks and cleanup on broken prefill paths."""

import json
from copy import deepcopy
from pathlib import Path

import yaml
import pytest
from occ_distill.models.loop_delta import LoopDeltaDecoder
from occ_distill.evaluation.mix_probe import collect, measure, moments, validate

import torch


def test_pinned_input_study():
    config = json.loads(Path("configs/distillation/mix_probe.json").read_text())
    validate(config)
    job = yaml.safe_load(Path("cryri_runs/mix_probe.yaml").read_text())
    assert job["cloud"]["description"] == "annekov_sid_noise_test_54"
    assert job["container"]["environment"]["COMET_MODE"] == "online"
    assert job["container"]["command"].strip().endswith("run_mix_probe.sh")
    for key in config["mix_study"]:
        bad = deepcopy(config)
        bad["mix_study"][key] = None
        with pytest.raises(ValueError):
            validate(bad)
    bad = deepcopy(config)
    bad["models"]["Loop"]["training.pt"] = "0" * 64
    with pytest.raises(ValueError):
        validate(bad)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_split_coefficients_and_full_tensor_errors(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    g = torch.Generator(device=device).manual_seed(7)
    samples = []
    for n in (33, 1, 41, 90, 2, 4):
        x, z, y = torch.randn(3, 1, n, 13, dtype=torch.float64, device=device, generator=g)
        x[..., 0] = z[..., 0]
        samples.append((x, z, y))
    train = [moments(*s) for s in samples[:3]]
    test = [moments(*s) for s in samples[3:]]
    record = measure(train, test)
    changed = measure(train, list(reversed(test)) + test[1:])
    assert changed["coefficients"] == record["coefficients"]
    assert record["coefficients"]["diagonal"][0] == 0

    # Weighted regression by directly stacking whole records / sqrt(length).
    def stack(k):
        return torch.cat([(s[k][0] - s[1][0]) / (s[0].size(1) ** 0.5) for s in samples[:3]])

    u, v = stack(2), stack(0)
    a = (u * v).sum() / v.square().sum()
    assert record["coefficients"]["mix"] == pytest.approx(float(a.clamp(0, 1)))
    assert record["coefficients"]["extrapolate"] == pytest.approx(float(a.clamp(-1, 1)))
    diag = torch.nan_to_num((u * v).sum(0) / v.square().sum(0)).clamp(-1, 1)
    assert record["coefficients"]["diagonal"] == pytest.approx(diag.tolist())
    for method, coef in record["coefficients"].items():
        c = torch.tensor(coef, device=device, dtype=torch.float64)
        ss = [float((z + c * (x - z) - y).square().sum() / x.size(1)) for x, z, y in samples[3:]]
        assert record["held"]["errors"][method] == pytest.approx(ss)
        ratio = sum(ss) / sum(record["held"]["errors"]["skip"])
        assert record["held"]["ratios"][method] == pytest.approx(ratio)
        assert (method in record["eligible"]) == (ratio <= 0.5)
    for (x, z, y), value in zip(samples[3:], record["held"]["explained_oracle"], strict=True):
        u, v = y - z, x - z
        scalar = (u * v).sum(-1, keepdim=True) / v.square().sum(-1, keepdim=True)
        explained = u.square().sum() - (u - v * scalar).square().sum()
        assert value == pytest.approx(float(explained / x.size(1)))


@pytest.mark.parametrize("raw", [-2, -0.8, 0.03, 0.6, 1.05])
def test_fixed_coefficients(raw):
    x = torch.ones(1, 2, 4, dtype=torch.float64)
    z = torch.zeros_like(x)
    data = [moments(x, z, raw * x)]
    result = measure(data, data)
    coeff = result["coefficients"]
    assert coeff["mix"] == pytest.approx(max(0, min(1, raw)))
    assert coeff["extrapolate"] == pytest.approx(max(-1, min(1, raw)))
    if -1 <= raw <= 1:
        assert result["held"]["ratios"]["diagonal"] < 1e-12
    data = [moments(z, z, x)]
    assert set(measure(data, data)["held"]["ratios"].values()) == {1}
    with pytest.raises(ValueError):
        measure(data, [moments(x, z, z)])
    with pytest.raises(ValueError):
        measure([moments(x, z, x * float("nan"))], data)


class Cell(torch.nn.Module):
    loop = LoopDeltaDecoder.loop

    def __init__(self):
        super().__init__()
        self.schedule = (0, 1, 2)
        self.input_mix = torch.tensor([0.7, 0.3])
        self.eval()

    def _iterate(self, hidden, depth, cache, valid, scan):
        return hidden + (depth + 1)


class Engine:
    def __init__(self, fail):
        self.layers = [Cell(), Cell()]
        self.fail = fail
        self.released = False
        self.out = []

    def prefill(self, prompts, max_new, pad_id):
        x = torch.tensor(prompts).float().unsqueeze(-1).expand(-1, -1, 13)
        for i, cell in enumerate(self.layers):
            if self.fail == "omit" and i == 1:
                return
            if self.fail == "repeat" and i == 1:
                cell = self.layers[0]
            if self.fail == "throw":
                raise RuntimeError("abort")
            if self.fail == "shape":
                x = x[:, :, :4]
            x = cell.loop(x, None, None, None)
        self.out.append(x)

    def release_batch(self):
        self.released = True


@pytest.mark.parametrize("fail", ["omit", "repeat", "throw", "training", "shape", None])
def test_visits_and_cleanup(fail):
    engine = Engine(fail)
    prompts = [[3, 5, 4], [8]]
    if fail:
        if fail == "training":
            engine.layers[1].train()
        with pytest.raises(RuntimeError if fail == "throw" else ValueError):
            collect(engine, prompts, engine.layers, 13)
    else:
        rows = collect(engine, prompts, engine.layers, 13)
        for prompt, x in zip(prompts, engine.out, strict=True):
            original = Engine(None)
            original.prefill([prompt], 1, 0)
            assert torch.equal(original.out[0], x)
        assert len(rows) == len(rows[0]) == 2
        expected = 2 - torch.tensor(0.7).tanh().item()
        assert rows[0][0][0][1].tolist() == pytest.approx([-expected] * 13)
    assert engine.released
    assert all("_iterate" not in vars(cell) for cell in engine.layers)
