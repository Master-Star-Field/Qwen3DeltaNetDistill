import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from occ_distill.candidate_b import admission, artifacts
from occ_distill.candidate_b.data import Corpus
from occ_distill.candidate_b.metrics import decision, strict_answer
from occ_distill.candidate_b.protocol import config, fingerprint, sha


def test_sealed_generations_are_atomic_and_resumable(tmp_path):
    student = torch.nn.Linear(2, 3)
    opt = torch.optim.AdamW(student.parameters())
    original = student.weight.detach().clone()
    ck = artifacts.Checkpoint(tmp_path, "sample", min_free_gib=0)
    ck.save(student, opt, 400, 90)
    ck.save(student, opt, 800, 190)
    assert [p.name for p in ck.folder.glob("*.pt")] == ["step-000800.pt"]
    with torch.no_grad():
        student.weight.zero_()
    assert ck.restore(student, opt) == (800, 190)
    torch.testing.assert_close(original, student.weight)
    with pytest.raises(ValueError):
        artifacts.Checkpoint(tmp_path, "wrong").current()
    (ck.folder / "step-000800.pt").write_bytes(b"truncated")
    with pytest.raises(ValueError):
        ck.restore(student, opt)


def test_online_requires_explicit_destination_and_continues_same_key(tmp_path, monkeypatch):
    c = config()
    monkeypatch.delenv("COMET_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        artifacts.valid_env(c)
    for key, v in {
        "COMET_API_KEY": "dummy",
        "COMET_PROJECT_NAME": "distill",
        "COMET_MODE": "online",
        "COMET_WORKSPACE": "example",
        "OCC_DISTILL_RUN_NAME": c["name"],
    }.items():
        monkeypatch.setenv(key, v)
    calls = []

    def start(**kw):
        key = kw["experiment_key"]
        calls.append(key)
        return SimpleNamespace(
            url=f"https://www.comet.com/example/distill/{key}",
            get_key=lambda: key,
            set_name=lambda n: None,
            log_parameters=lambda d: None,
            end=lambda: None,
        )

    monkeypatch.setitem(sys.modules, "comet_ml", SimpleNamespace(start=start))
    for _ in range(2):
        with artifacts.online(tmp_path, c, "abc"):
            pass
    assert len(calls) == 2 and calls[0] == calls[1]
    assert "dummy" not in (tmp_path / "runs/comet-b.json").read_text()
    with pytest.raises(ValueError):
        with artifacts.online(tmp_path, c, "other"):
            pytest.fail()


def test_physical_reservations_and_queue_not_just_utilization():
    gpu = admission.digest("1")
    options = dict(
        name="test",
        phase="execute",
        manifest="source",
        release="data",
        now=1000,
        workspace="lab",
        host="abc-mpimaster-0",
        gpu=gpu,
    )
    g = dict(
        name="test",
        phase="execute",
        manifest="source",
        release="data",
        job_id="abc",
        hostname="abc-mpimaster-0",
        gpu_sha256=gpu,
        workspace_sha256=admission.digest("lab"),
        all_projects=True,
        all_sessions=True,
        all_nodes=True,
        free_on_allocation=True,
        scheduler_enforced=True,
        queue_checked=True,
        processes_checked=True,
        observed_at=960,
        expires_at=1200,
        other_work_on_gpu=0,
        pending_on_gpu=False,
        gpu_nodes={
            admission.digest(str(i)): admission.digest("node-A" if i < 5 else "node-B")
            for i in range(1, 6)
        },
        allocated_or_reserved=[gpu, admission.digest("2"), admission.digest("3")],
        possible_concurrent=[admission.digest("4"), admission.digest("5"), gpu],
    )
    admission.verify(g, **options)
    for change in (
        dict(possible_concurrent=[admission.digest(str(i)) for i in range(4, 7)]),
        dict(gpu_nodes=dict.fromkeys(g["gpu_nodes"], admission.digest("node-A"))),
        dict(gpu_nodes={}),
        dict(all_nodes=False),
        dict(all_sessions=False),
        dict(free_on_allocation=False),
        dict(other_work_on_gpu=1),
        dict(pending_on_gpu=True),
        dict(observed_at=700),
        dict(scheduler_enforced=False),
        dict(job_id="other"),
        dict(phase="resume"),
        dict(processes_checked=False),
        dict(all_projects=False),
        dict(manifest="invalid"),
    ):
        with pytest.raises(RuntimeError):
            admission.verify({**g, **change}, **options)

    members = ["annekov_sid_noise_test_107", "annekov_sid_noise_test_108"]
    nodes = {gpu: admission.digest(options["host"])}
    old = [admission.digest(f"worker-{i}") for i in range(2, 7)]
    nodes.update({admission.digest(str(i)): s for i, s in enumerate(old, 2)})
    explicit = dict(
        members=members,
        job_id="abc",
        gpu_sha256=gpu,
        existing_workers=sorted(old),
        manifest="source",
        release="data",
    )
    for member in members:
        six = dict(
            g,
            gpu_nodes=nodes,
            allocated_or_reserved=list(nodes),
            possible_concurrent=[],
            name=member,
        )
        params = dict(options, name=member)
        with pytest.raises(RuntimeError):
            admission.verify(six, **params)
        admission.verify(dict(six, single_job_approval=explicit), **params)
        for change in (
            dict(job_id="unrelated"),
            dict(gpu_sha256=admission.digest("7")),
            dict(existing_workers=old[1:]),
            dict(manifest="another"),
            dict(release="another"),
            dict(members=members[::-1]),
        ):
            with pytest.raises(RuntimeError):
                admission.verify(dict(six, single_job_approval={**explicit, **change}), **params)
        allowed = dict(six, single_job_approval=explicit)
        for change in (
            dict(possible_concurrent=[gpu]),
            dict(task="other"),
            dict(allocated_or_reserved=[*nodes, admission.digest("7")]),
        ):
            with pytest.raises(RuntimeError):
                admission.verify({**allowed, **change}, **params)
        with pytest.raises(RuntimeError):
            admission.verify(dict(allowed, name="test"), **options)


def test_dispatch_rejects_duplicated_and_stale_queue():
    active = dict(status="running", id="task", name="sample", cwd="example")
    q = dict(
        submission=dict(job_id="job"),
        worker=dict(heartbeat=950),
        deadline=1100,
        stop_requested=False,
        status="open",
        tasks=[active],
    )
    args = ("job", "sample", Path("example"), "task", 1000)
    admission.check_queue(q, *args)
    with pytest.raises(RuntimeError):
        admission.check_queue({**q, "tasks": [active, active]}, *args)
    with pytest.raises(RuntimeError):
        admission.check_queue({**q, "worker": dict(heartbeat=500)}, *args)


def small_pack(tmp_path, damage=None):
    c = dict(
        steps=1,
        tokens=3,
        nonpad_tolerance=0.02,
        mixture=[dict(key="item", domain="d", tokens=3, buckets={"3": 1})],
        held_out_per_domain={s: 1 for s in ("router_fit", "calibration", "dev", "independent")},
    )
    index = []
    partitions = {}
    data = bytearray()
    for i, split in enumerate(["train", *c["held_out_per_domain"]]):
        ids = np.asarray([8 + i, 29, 248046], dtype="<u4").tobytes()
        sig = hashlib.sha256(ids).hexdigest()
        r = dict(
            src="item",
            offset=i * 3,
            n=3,
            sha=sig,
            keys=[sig, f"row{i}", f"template{i}"],
            a=[[1, 3]],
            verified=True,
        )
        if i == 4 and damage == "reuse":
            r["keys"][-1] = "template0"
        if i == 3 and damage == "label":
            r["a"] = [[0, 3]]
        index.append(dict(partition=split, step=1, domain="d", capacity=3, rows=[r]))
        partitions[split] = dict(units=1, tokens=3, examples=1)
        data.extend(ids)
    (tmp_path / "tokens.bin").write_bytes(data)
    (tmp_path / "units.jsonl").write_text("".join(json.dumps(r) + "\n" for r in index))
    manifest = dict(
        schema=1,
        config=fingerprint(c),
        partitions=partitions,
        files={p: sha(tmp_path / p) for p in ("units.jsonl", "tokens.bin")},
        domains=dict(d=dict(tokens=3, by_source=dict(item=3))),
        inputs=dict(evidence="a" * 64, filters={"item": dict(lex="yes", sem="yes")}),
    )
    artifacts.atomic(tmp_path / "manifest.json", manifest)
    (tmp_path / "READY").write_text(sha(tmp_path / "manifest.json"))
    return c


def test_integrity(tmp_path):
    c = small_pack(tmp_path)
    assert Corpus(tmp_path, c).verify()["independent"]["units"] == 1
    (tmp_path / "READY").write_text("dead")
    with pytest.raises(ValueError):
        Corpus(tmp_path, c)


@pytest.mark.parametrize("defect", ["reuse", "label"])
def test_split_collision_or_future_input(tmp_path, defect):
    c = small_pack(tmp_path, defect)
    with pytest.raises(ValueError):
        Corpus(tmp_path, c).verify()


def test_tiny_scoring_rules():
    assert decision(dict(positive=[0, 2]), [-1100.0, -1100.0, -1100.0, -1100.0]) == 0.5
    assert decision(dict(target=1, lengths=[1, 4]), [-1.0, -2.0]) == 1
    assert strict_answer("#### -1,452.00. Question: none") == "-1452.00"
    assert strict_answer("result 3</s> #### 3") is None
    assert strict_answer("####3") is None


def test_receipt_timeout_and_path_validation(tmp_path, monkeypatch):
    dst = tmp_path / "allocation.json"
    monkeypatch.setenv("OCC_B_GRANT", str(dst))
    with pytest.raises(RuntimeError, match="no fresh allocation"):
        admission.await_grant(tmp_path, timeout=0)
    dst.write_text("{}")
    assert admission.await_grant(tmp_path, timeout=0) == dst
    monkeypatch.setenv("OCC_B_GRANT", str(tmp_path.parent / "unexpected.json"))
    with pytest.raises(RuntimeError):
        admission.await_grant(tmp_path, timeout=0)


def test_resume_never_promotes_a_training_only_request(tmp_path):
    from occ_distill.candidate_b.worker import intended_action

    for action in ("execute", "train-only"):
        artifacts.atomic(tmp_path / "binding.json", dict(action=action))
        assert intended_action(tmp_path, "resume") == action
        with pytest.raises(RuntimeError):
            intended_action(tmp_path, "evaluate")
    artifacts.atomic(tmp_path / "exports/policy.json", {"state": "frozen"})
    artifacts.atomic(tmp_path / "runs/independent.json", {"checked": True})
    artifacts.seal(tmp_path, training_only=True)
    artifacts.verify_training(tmp_path)
    assert not (tmp_path / "COMPLETE").exists()
    assert intended_action(tmp_path, "evaluate") == "evaluate"
    with pytest.raises(RuntimeError, match="already complete"):
        intended_action(tmp_path, "resume")
    artifacts.atomic(tmp_path / "runs/independent.json", {"changed": True})
    with pytest.raises(ValueError, match="modified training"):
        artifacts.verify_training(tmp_path)


def test_default_worker_operation_has_no_allocation_or_tracking(monkeypatch):
    from occ_distill.candidate_b import worker

    modes = []

    def inputs(c, phase):
        modes.append(phase)
        return (None,) * 10 + ("verified",)

    def forbidden(*a, **kw):
        pytest.fail("preflight attempted work outside local validation")

    monkeypatch.setattr(worker, "inputs", inputs)
    for method in ("execute", "valid_env", "exclusive", "prepare", "online"):
        monkeypatch.setattr(worker, method, forbidden)
    monkeypatch.setattr(sys, "argv", ["worker"])
    worker.main()
    assert modes == ["check-inputs"]
    monkeypatch.setattr(sys, "argv", ["worker", "--execute", "--check-inputs"])
    with pytest.raises(SystemExit) as exc:
        worker.main()
    assert exc.value.code == 2 and modes == ["check-inputs"]


def test_study_preflight_is_read_only_and_uses_separate_profile(monkeypatch):
    from occ_distill.candidate_b import worker
    from occ_distill.candidate_b.protocol import fingerprint

    calls = []

    def inputs(c, phase, *, data_config):
        assert c["candidate"] == "B+" and data_config["candidate"] == "B"
        assert c["name"] != data_config["name"] and c["checkpoint_interval"] == 0
        assert c["data_config_sha256"] == fingerprint(data_config)
        calls.append(phase)
        return (None,) * 10 + ("verified",)

    def forbidden(*a, **kw):
        pytest.fail("study preflight attempted external work")

    monkeypatch.setattr(worker, "inputs", inputs)
    for method in ("execute", "valid_env", "exclusive", "prepare", "online"):
        monkeypatch.setattr(worker, method, forbidden)
    monkeypatch.setattr(sys, "argv", ["worker", "--b-plus"])
    worker.main()
    assert calls == ["check-inputs"]
