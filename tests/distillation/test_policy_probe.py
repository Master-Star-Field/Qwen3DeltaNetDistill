import json

import pytest
from occ_distill.training.grpo import pack_rollout_group, clipped_policy_loss
from occ_distill.training.policy_probe import (
    render,
    metrics,
    make_plan,
    summarize,
    prob_shift,
    score_text,
    write_check,
    sync_sampler,
    backprop_group,
)

import torch


class Template:
    def apply_chat_template(self, messages, **kwargs):
        assert messages == [{"role": "user", "content": "Only the question"}]
        assert kwargs["add_generation_prompt"] and not kwargs["enable_thinking"]
        return [1, 2, 3]

    def encode(self, prefix, add_special_tokens):
        assert prefix == "####" and not add_special_tokens
        return [5]


def test_freeze_policy_lineage(tmp_path):
    from occ_distill.runtime.io import sha256
    from occ_distill.models.loop_delta import ARCHITECTURE
    from occ_distill.training.policy_probe import check_parent

    head = tmp_path / "channel-selection.json"
    weight = tmp_path / "training.pt"
    weight.write_bytes(b"trained-weights")
    (tmp_path / "READY").write_text("complete")
    manifest = {"training_sha256": sha256(weight), "step": 256}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    selection = dict(
        variant="loop_delta",
        active_groups=[3, 4, 6, 7],
        architecture=ARCHITECTURE,
        schedules={str(i): [0, 1, 2] for i in [3, 4, 6, 7]},
    )
    head.write_text(json.dumps(selection))
    cfg = dict(
        variant="loop_delta",
        active_groups=[3, 4, 6, 7],
        update_groups=[6, 7],
        parent_step=256,
        selection_sha256=sha256(head),
        checkpoint_sha256=sha256(weight),
    )
    check_parent(tmp_path, cfg)
    for updates in (
        {"variant": "wrr"},
        {"active_groups": [6, 7]},
        {"update_groups": [0, 1]},
        {"parent_step": 0},
        {"update_groups": [7, 7]},
        {"checkpoint_sha256": "0" * 64},
    ):
        with pytest.raises(ValueError):
            check_parent(tmp_path, {**cfg, **updates})
    selection["schedules"]["7"] = [0, 2]
    head.write_text(json.dumps(selection))
    with pytest.raises(ValueError, match="three"):
        check_parent(tmp_path, {**cfg, "selection_sha256": sha256(head)})


def test_prompt_has_no_label_or_solution():
    task = {"prompt": "Only the question", "solution": "never copy", "target": "57893"}
    assert render(Template(), task) == [1, 2, 3]
    assert render(Template(), task, "####") == [1, 2, 3, 5]
    with pytest.raises(ValueError):
        render(Template(), task, "#### 57893")


def test_fixed_plan_is_disjoint():
    cfg = {"seed": 20, "per_family": 2, "steps": 4, "marker_arm": True}
    tasks = [dict(split="policy", family=f, id=f + str(i)) for f in ("a", "b") for i in range(4)]
    plan = make_plan(tasks, cfg)
    assert make_plan(tasks, cfg) == plan
    assert len({t["id"] for t, _ in plan}) == 4
    assert sum(bool(prefix) for _, prefix in plan) == 2
    tasks[0]["split"] = "policy_dev"
    with pytest.raises(ValueError):
        make_plan(tasks, cfg)


def test_reward_order_and_format():
    math = {"kind": "math", "target": "36"}
    assert score_text(math, "I got 36") == (0.0, False, False)
    assert score_text(math, "#### 36\n#### 36") == (0.0, False, False)
    assert score_text(math, "#### 37") == (0.0, False, True)
    assert score_text(math, "#### 36") == (1.0, True, True)
    task = {"kind": "ordered_ids", "ordered": True, "target": ["9", "8", "7"]}
    assert score_text(task, "#### 7, 8, 9") == (1 / 3, False, True)
    result = dict(
        kind="math",
        exact=[True, False],
        format_valid=[True, True],
        truncated=[False, False],
        completion_ids=[[1], [2, 3]],
        score=[1.0, 0.0],
    )
    assert metrics(result)["mixed"] == 1
    assert (
        summarize([result, dict(result, kind="ordered_ids")])["ledger"]["sampled_accuracy"] == 0.5
    )


def test_response_microbatches_have_dense_token_gradient():
    student = torch.nn.Embedding(9, 1)
    reference = torch.nn.Embedding(9, 1)
    with torch.no_grad():
        student.weight.fill_(-0.41)
        reference.weight.fill_(-0.44)
    record = {
        "completion_ids": [[1, 2], [5], [6, 1, 6]],
        "score": [0.0, 1.0, 0.5],
        "prompt_ids": [7, 8],
        "rollout_logprobs": [[-0.4, -0.5], [-0.4], [-0.4, -0.6, -0.3]],
        "temperature": 0.8,
    }

    def scorer(model, prompt, completion, *, temperature, chunk):
        assert prompt.tolist() == [7, 8] and temperature == 0.8
        return model(completion).squeeze(-1)

    cfg = {"context_chunk": 8, "clip": 0.2, "kl_weight": 0.04}
    summary = backprop_group(student, reference, record, 0, cfg, scorer=scorer)
    expected = student.weight.grad.clone()
    assert reference.weight.grad is None and summary["response_tokens"] == 6
    student.zero_grad()
    tokens, logp, mask, adv = pack_rollout_group(record, 0)
    current = student(tokens[:, 2:]).squeeze(-1)
    ref = reference(tokens[:, 2:]).squeeze(-1)
    loss = clipped_policy_loss(current, logp, ref, adv, mask, clip=0.2, kl_weight=0.04)
    loss.backward()
    assert float(loss.detach()) == pytest.approx(summary["loss"], abs=1e-6)
    torch.testing.assert_close(student.weight.grad, expected)
    assert torch.all(student.weight.grad[[0, 7, 8]] == 0)
    assert student.weight.grad[5] < 0
    assert student.weight.grad[2] > 0
    assert reference.weight.grad is None


def test_clip_and_reject_invalid_logprobs():
    d, m = prob_shift(torch.tensor([-1.0, -0.7, -1.3]), torch.tensor([-1.0] * 3), 0.2)
    assert m.tolist() == [False, True, True]
    with pytest.raises(ValueError):
        prob_shift(torch.tensor([float("nan")]), torch.zeros(1), 0.2)


def test_sampler_update_retains_graph_addresses():
    src = {"w": torch.tensor([0.1, 0.2], dtype=torch.float32)}
    dst = {"w": torch.zeros(2, dtype=torch.bfloat16)}
    addr = dst["w"].data_ptr()
    assert sync_sampler(src, dst) == 2
    assert dst["w"].data_ptr() == addr
    assert sync_sampler(src, dst) == 0
    with pytest.raises(ValueError):
        sync_sampler(src, src)


def test_export_preserves_nontarget_weights(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        "occ_distill.training.policy_probe.shutil.disk_usage",
        lambda _: SimpleNamespace(free=10 * 2**30),
    )
    checkpoint = tmp_path / "parent"
    checkpoint.mkdir()
    original = {"groups": {"a": torch.ones(2), "b": torch.arange(10, dtype=torch.float32)}}
    torch.save(original, checkpoint / "training.pt")
    (checkpoint / "channel-selection.json").write_text(json.dumps({"variant": "wrr"}))
    result = write_check(
        tmp_path / "out", checkpoint, {"a": torch.zeros(2)}, 2, 1, {"checkpoint_sha256": "parent"}
    )
    saved = torch.load(tmp_path / "out/training.pt", weights_only=True)
    torch.testing.assert_close(saved["groups"]["b"], original["groups"]["b"])
    assert result["changed_bfloat16"] == {"a": 2}
    assert (tmp_path / "out/READY").is_file()
    assert torch.load(checkpoint / "training.pt", weights_only=True)["groups"]["a"].sum() == 2
