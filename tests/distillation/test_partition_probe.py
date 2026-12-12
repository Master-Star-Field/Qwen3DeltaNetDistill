import pytest
from occ_distill.evaluation.partition_probe import choose, end_gate

import torch


def test_screen_compares_to_faster_control_and_requires_accuracy():
    ok = dict(valid=True, relative_l2=0.001)
    base = dict(
        native_first=dict(us=9.9),
        native_last=dict(us=11.2),
        legacy=dict(us=9.7, **ok),
        n32=dict(us=7.0, valid=False, relative_l2=0.04),
    )
    assert choose(base) == "native"
    assert choose(dict(base, n32s4=dict(us=8.5, **ok))) == "n32s4"
    assert choose(dict(base, n32s4=dict(us=float("nan"), **ok))) == "native"
    with pytest.raises(ValueError):
        choose(base, 0.95)


def test_device_gate_detects_order_memory_and_logit_regression():
    def case(ms, peak=2048):
        return dict(samples_ms=[ms] * 5, ms=ms, live_peak_bytes=peak)

    good = dict(agreement=1.0, kl=0.00002, max_abs_logit=0.1)
    times = dict(native=[case(10), case(10.1)], chosen=[case(9.3), case(9.35)])
    assert end_gate(times, [good])["eligible"]
    for change in (dict(agreement=0.95), dict(kl=0.0006)):
        assert not end_gate(times, [good | change])["eligible"]
    assert not end_gate(dict(times, chosen=[case(9), case(10.1)]), [good])["eligible"]
    assert not end_gate(dict(times, chosen=[case(9), case(9, 45 * 2**20)]), [good])["eligible"]
    with pytest.raises(ValueError):
        end_gate(times, [])
    with pytest.raises(ValueError):
        end_gate(dict(times, chosen=[case(9)]), [good])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
def test_graph_replay_timer_with_portable_layout(monkeypatch):
    from occ_distill.evaluation import partition_probe
    from occ_distill.models.loop_delta import LoopLinear
    from occ_distill.models.loop_partition import active, layouts, portable_partition

    linear = torch.nn.Linear(640, 128, bias=False, device="cuda", dtype=torch.bfloat16)
    layer = LoopLinear(linear, 64, trainable=False)
    layer.initialize([linear.weight] * 3, 0)
    x = torch.randn(8, 1, 640, device="cuda", dtype=torch.bfloat16)
    expected = (
        torch.nn.functional.linear(x.float(), linear.weight.detach().float()).bfloat16().float()
    )

    def reference(data, core, codes, scales, group):
        layout = active(8, *core.shape, group)
        return portable_partition(data, core, codes, scales, group, layouts(8)[layout])

    monkeypatch.setattr(partition_probe, "project", reference)
    with torch.inference_mode():
        out = partition_probe.measure_shape([(x, layer, 1, expected)], (8, 128, 640, 64), "n32s4")
    assert out["valid"] and len(out["samples_us"]) == 5 and out["us"] > 0
    assert active(8, 128, 640, 64) == "legacy"
