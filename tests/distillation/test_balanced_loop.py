"""Eight-group, one complete epoch, with a sealed mixed-domain development set."""

import json
from copy import deepcopy
from pathlib import Path
from statistics import fmean
from collections import defaultdict

import yaml
import pytest
from occ_distill.training.balanced_dev import (
    DOMAINS,
    domain_of,
    add_metrics,
    select_balanced,
    check_validation,
    summarize_domains,
)
from occ_distill.training.loop_recovery import check_profile, learning_rate, probe_records

ROOT = Path(__file__).resolve().parents[2]


def cfg():
    return json.loads((ROOT / "configs/distillation/loop_full.json").read_text())


def test_launch():
    c = cfg()
    assert c["active_groups"] == list(range(8))
    assert c["budget"] == {"train": [8202, 9223234], "validation": [144, 258709]}
    check_profile(
        c,
        {
            "gsm8k_rows": 0,
            "splits": {k: dict(records=n, tokens=t) for k, (n, t) in c["budget"].items()},
        },
    )
    assert learning_rate(c, 128) == 2e-7
    assert learning_rate(c, 8202) == pytest.approx(2e-8)
    job = yaml.safe_load((ROOT / "cryri_runs/loop_full.yaml").read_text())
    assert job["container"]["environment"]["OCC_LOOP_PROFILE"] == "loop_full"
    assert job["container"]["environment"]["COMET_MODE"] == "online"
    script = (ROOT / "scripts/distillation/run_relaxed_loop.sh").read_text()
    assert f"loop-guarded-{c['manifest_sha256'][:12]}" in script
    assert "policy.jsonl" not in script and "policy_dev.jsonl" not in script
    assert "--models OCC,Full --suites tiny,ruler" in script


def test_domains_and_no_proxy():
    cases = ["math", "ordering", "replay_3", "follow_links"]
    assert tuple(map(domain_of, cases)) == DOMAINS
    with pytest.raises(ValueError):
        domain_of("retrieval")
    c = cfg()
    examples = [
        dict(recovery_domain=x, ids=[3, 2], record_id=str(j))
        for x, n in zip(cases, [96, 24, 8, 16], strict=True)
        for j in range(n)
    ]
    check_validation(c, examples)
    with pytest.raises(ValueError):
        check_validation(c, examples[:-1])
    with pytest.raises(ValueError, match="Missing validation domains"):
        probe_records(examples)
    examples[-1]["recovery_domain"] = "key_lookup"
    assert [r["recovery_domain"] for r in probe_records(examples)] == [
        "replay_3",
        "math",
        "ordering",
        "key_lookup",
    ]
    examples[96 + 24 + 1]["recovery_domain"] = "replay_0"
    assert [r["recovery_domain"] for r in probe_records(examples)] == [
        "replay_3",
        "math",
        "replay_0",
        "key_lookup",
    ]
    check_validation(c, examples)


def test_weighting():
    sums = defaultdict(float)
    counts = defaultdict(int)
    names = ["math", "ordering", "replay_1", "count_tags", "math"]
    for i, domain in enumerate(names, 1):
        add_metrics(
            sums,
            counts,
            dict(recovery_domain=domain, ids=[2] * (i + 1)),
            dict(kl=i**2, ce=0.2, hidden_nmse=0.3),
        )
    data = {name: x / counts[name] for name, x in sums.items()}
    summarize_domains(data, counts, {"domain_counts": dict(math=2, ordering=1, replay=1, ledger=1)})
    assert data["macro_kl"] == (13 + 4 + 9 + 16) / 4
    assert data["token_kl"] == sum(i**3 for i in range(1, 6)) / 15
    assert data["macro_ce"] == pytest.approx(0.2)
    counts["ledger_kl"] = 0
    with pytest.raises(ValueError, match="Incomplete"):
        summarize_domains(
            data, counts, {"domain_counts": dict(math=2, ordering=1, replay=1, ledger=1)}
        )


def metrics(kl=(1, 1, 1, 1), inc=0.0):
    out = {}
    for key, vals in (("kl", kl), ("ce", (1, 1, 1, 1 + inc)), ("hidden_nmse", (0.1,) * 4)):
        out.update({f"{d}_{key}": x for d, x in zip(DOMAINS, vals, strict=True)})
        out[f"macro_{key}"] = fmean(vals)
        out[key] = sum(x * w for x, w in zip(vals, (96, 24, 8, 16), strict=True)) / 144
    return out


def test_select_domain_gate_and_fallback():
    c = cfg()
    options = {
        512: metrics((0.01, 0.01, 0.01, 1.16)),
        2048: metrics((0.1, 0.1, 0.1, 1.05), inc=0.03),
        4096: metrics((0.4, 0.7, 0.7, 0.97)),
        6144: metrics((0.3, 0.8, 0.8, 1)),
        8202: metrics((0.4, 0.7, 0.7, 0.97)),
    }
    chosen, table = select_balanced(options, metrics(), c)
    assert chosen == 4096 and table[4096]["eligible"]
    assert options[6144]["kl"] < options[4096]["kl"]
    assert not table[512]["eligible"] and table[512]["ce_gate"]
    assert not table[2048]["ce_gate"]
    options = {
        k: metrics((0.01, 0.01, 0.01, v))
        for k, v in zip(options, (1.3, 1.2, 1.25, 1.26, 1.3), strict=True)
    }
    chosen, table = select_balanced(options, metrics(), c)
    assert chosen == 2048 and not any(x["eligible"] for x in table.values())


@pytest.mark.parametrize("case", ["missing", "initial", "false_mean", "nonfinite"])
def test_tampering(case):
    c = cfg()
    options = {k: deepcopy(metrics()) for k in c["validate_steps"]}
    if case == "missing":
        del options[8202]
    elif case == "initial":
        options[0] = metrics()
    elif case == "false_mean":
        options[512]["macro_kl"] = 0.01
    else:
        options[512]["kl"] = float("nan")
    with pytest.raises(ValueError):
        select_balanced(options, metrics(), c)


def test_validate_logs_all_domains_once(monkeypatch):
    from occ_distill.training import network

    c = cfg()
    c["budget"]["validation"] = [5, 20]
    c["balanced_validation"]["domain_counts"] = dict(math=2, ordering=1, replay=1, ledger=1)
    records = [
        {"ids": [1] * (j + 1), "recovery_domain": domain}
        for j, domain in enumerate(["math", "replay_2", "math", "follow_links", "ordering"], 1)
    ]
    dev = network.StreamingTeacher(None, records, 512)
    captured = []
    monkeypatch.setattr(network, "emit", lambda tag, **data: captured.append((tag, data)))
    monkeypatch.setattr(network, "teacher_cache", lambda teacher, rows, width, global_only: rows)
    monkeypatch.setattr(
        network,
        "sequence",
        lambda teacher, groups, record, cfg, phase: dict(
            kl=len(record["ids"]) - 1, ce=0.2, hidden_nmse=0.3, assistant_ce=0.4
        ),
    )
    actual = network.validate(None, None, dev, c, 512, "trained")
    assert captured == [("network_dev", dict(actual, step=512, phase="trained"))]
    assert actual["kl"] == 3 and actual["macro_kl"] == (2 + 2 + 4 + 5) / 4
    assert actual["token_kl"] == pytest.approx(55 / 15)
    assert actual["assistant_ce_replay_2"] == 0.4
    del c["balanced_validation"]
    original = network.validate(None, None, dev, c, 512, "trained")
    assert all(actual[k] == v for k, v in original.items())
    assert "macro_kl" not in original
