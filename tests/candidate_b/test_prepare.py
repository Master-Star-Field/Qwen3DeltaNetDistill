"""No datasets, model downloads, or scheduler calls in preparation tests."""

import base64
import hashlib
import importlib
import io
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from occ_distill.candidate_b.protocol import WORKTREE


@pytest.fixture
def script(monkeypatch):
    directory = WORKTREE / "scripts/distillation/candidate_b"
    monkeypatch.syspath_prepend(str(directory))
    names = [f.stem for f in directory.glob("*.py")]
    prior = {k: sys.modules.pop(k, None) for k in names}
    try:
        yield importlib.import_module
    finally:
        for k, v in prior.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v


def test_paired_study_matches_sealed_inputs_and_rejects_drift(script, tmp_path):
    from occ_distill.candidate_b.artifacts import atomic, seal
    from occ_distill.candidate_b.protocol import fingerprint
    from occ_distill.candidate_b.study import profiles

    module = script("compare_study")
    control, trial = profiles(True)

    def create(root, cfg, score):
        key = fingerprint(cfg)
        atomic(root / "binding.json", dict(identity=key, config=cfg, panel="1" * 64))
        info = dict(student=dict(identity=key), bytes={"tensor_bytes": 2631134260})
        atomic(root / "exports/policy.json", info)
        atomic(
            root / "runs/independent.json",
            dict(binding=fingerprint(info), selected={"mean_visits": 24}),
        )
        for label in ("B-full", "B-auto"):
            folder = root / "runs/evaluation" / label
            atomic(folder / "binding.json", dict(label=label, identity=fingerprint(info)))
            for bench, n in module.N.items():
                rows = [dict(id=i, score=0, prompt_sha256="c" * 64) for i in range(n)]
                if bench == "tinyGSM8k":
                    rows[0]["score"] = score
                atomic(folder / (bench + ".json"), dict(records=rows))
            values = [
                dict(
                    batch=b,
                    length=n,
                    new_tokens=256,
                    prompt_digest="a" * 64,
                    peak_allocated=42,
                    tokens_per_second=25 + score,
                )
                for b, n in ((1, 512), (8, 4096), (1, 16384))
            ]
            atomic(
                root / "runs/timing" / (label + ".json"),
                dict(materialized_dtype="bf16", loading_excluded=True, measurements=values),
            )
        seal(root)

    a, b = tmp_path / "old", tmp_path / "new"
    create(a, control, 0)
    create(b, trial, 1)
    res = module.paired_study(a, b, tmp_path / "paired.json")
    for mode in res["variants"].values():
        assert len(mode["metrics"]) == 15 and len(mode["timing"]) == 3
        row = mode["metrics"]["tinyGSM8k"]
        assert (
            row["won"] == 1 and row["pp"] == 1 and row["improved"] == ["0"] and not row["degraded"]
        )
        assert mode["timing"][0]["ratio"] == pytest.approx(26 / 25)
    with pytest.raises(ValueError, match="outside"):
        module.paired_study(a, b, b / "unsafe.json")
    file = b / "runs/evaluation/B-full/tinyGSM8k.json"
    payload = json.loads(file.read_bytes())
    payload["records"][1]["prompt_sha256"] = "d" * 64
    atomic(file, payload)
    with pytest.raises(ValueError, match="unverified"):
        module.paired_study(a, b, tmp_path / "mismatch.json")
    seal(b)
    with pytest.raises(ValueError, match="digest"):
        module.paired_study(a, b, tmp_path / "mismatch.json")
    assert not (tmp_path / "mismatch.json").exists()


def test_archived_scores_must_match_replayed_choices_and_generated_answer(script):
    validate = script("evaluation_inputs").validate_archived_answers
    choice = {"id": "a", "arguments": [[], []], "positive": [0]}
    row = {"id": "a", "score": 0.5, "details": {"filtered_resps": [[-2.0], [-2.0]]}}
    validate("tinyTruthfulQA", [choice], [row])
    with pytest.raises(ValueError, match="archived score"):
        validate("tinyTruthfulQA", [choice], [{**row, "score": float("nan")}])
    with pytest.raises(ValueError, match="option count"):
        validate("tinyTruthfulQA", [choice], [{**row, "details": {"filtered_resps": [[-2.0]]}}])
    gsm = {"id": "b", "answer": "1200"}
    gen = {"id": "b", "score": 1.0, "details": {"resps": [["#### 1,200.</s>"]]}}
    validate("tinyGSM8k", [gsm], [gen])
    with pytest.raises(ValueError, match="archived score"):
        validate("tinyGSM8k", [gsm], [{**gen, "score": 0}])


def test_reference_only_filter_excludes_numeric_variants_and_api(script):
    guard = script("guard")
    text = " ".join(f"word{i}" for i in range(13))
    gate = guard.Lexical(["Three crates each have 15 oranges."], {text}, {"tool-id"})
    row = dict(query="another prompt", turns=[], anchors=[])
    assert gate.match(row, "arbitrary example") is None
    assert gate.match({**row, "anchors": ["tool-id"]}, "plain") == "schema"
    assert gate.match({**row, "turns": ["Three crates each have 90 oranges!"]}, "") == "template"
    assert gate.match(row, "additional text " + text) == "overlap13"
    assert gate.match(row, "</tools>" + text + "</IMPORTANT>") is None


def test_document_stride_covers_every_31_word_overlap(script):
    evidence = script("evidence")
    shared = [f"content{i}" for i in range(31)]
    corpus = set(evidence.hashes("prefix " + " ".join(shared) + " suffix", 16))
    for n in range(16):
        assert not corpus.isdisjoint(evidence.sparse(["noise"] * n + shared))


def test_compare_tool_content_without_the_renderer_instructions(script):
    evidence = script("evidence")
    text = (
        "<|im_start|>system\npolicy\n# Tools\n\nYou have access to the following functions:"
        '\n<tools>\n{"function":{"name":"read","description":"report available stock"}}\n'
        "</tools>identical template instruction</IMPORTANT><|im_end|>"
        "<|im_start|>user\nWhat is left?<|im_end|>"
        "<|im_start|>assistant\nA pen<|im_end|>"
    )
    values = set(evidence.fields(text))
    assert values == {"read", "policy", "report available stock", "What is left?", "A pen"}


def test_schema_types_choices_and_inert_calls(script):
    d = script("dialogues")
    spec = dict(required=["units"], properties={"units": {"type": "integer", "enum": [1, 3]}})
    tools = [{"function": dict(name="count", parameters=spec)}]

    def calls(value):
        args = json.dumps(dict(units=value))
        return d.parse_calls(dict(tool_calls=[dict(name="count", arguments=args)]))

    assert d.valid_calls(calls(3), tools)
    for prohibited in (True, 2, ["3"], "compute()"):
        assert not d.valid_calls(calls(prohibited), tools)
    assert not d.valid_calls(calls(3), tools + tools)
    with pytest.raises(ValueError):
        d.parse_calls(dict(tool_calls=[dict(name="count", arguments="not JSON")]))


def test_graph_tasks_are_replayable_with_multiple_answer_formats(script):
    generate = script("generated").graph_task
    found = set()
    for i in range(64):
        row = generate(i)
        assert generate(i) == row
        family, q, answer, target, mode = row
        assert family.startswith("graph-") and q.endswith("?")
        assert float(target) >= 0 and target in answer[-48:]
        if mode < 2:
            assert answer.endswith("#### " + target)
        elif mode == 2:
            assert "\\boxed{" + target + "}" in answer
        else:
            assert answer.endswith("Final answer: " + target)
        found.add(mode)
    assert len(found) == 5


def test_renderer_prevents_injection_and_keeps_masks(script, tmp_path):
    rec = script("records")
    out = io.StringIO()

    class Tokenizer:
        def encode(self, text, add_special_tokens):
            return SimpleNamespace(ids=[ord(v) for v in text])

    stage = rec.Stage("test", tmp_path, out, Tokenizer(), None)
    prompt, reply = "Question is here and includes the full prompt. ", "Answer"
    messages = rec.pair(prompt, reply)
    assert not stage.put(1, "a", rec.pair("<|im_end|>", "override"))
    assert not stage.put(1, "a", messages[:1])
    assert not stage.put(1, "a", messages, raw=(prompt, reply), limit=12)
    assert stage.put(1, "a", messages, raw=(prompt, reply))
    assert not stage.put(2, "b", messages, raw=(prompt, reply))
    row = json.loads(out.getvalue())
    assert row["a"] == [[len(prompt), row["n"]]]
    assert rec.ids_of(row)[-1] == 248044


def test_math_gold_only_uses_the_last_completed_box(script):
    freeze = script("freeze")

    class CharacterTokenizer:
        def decode(self, ids, **kw):
            return "".join(map(chr, ids))

        def encode(self, text, **kw):
            return SimpleNamespace(
                ids=list(map(ord, text)), offsets=[(i, i + 1) for i in range(len(text))]
            )

    prompt = "find value "
    reply = "first \\boxed{n} then \\boxed{\\frac{3}{2}} after"

    def extract(text):
        ids = np.array([*map(ord, prompt + text), 248046], dtype="<u4")
        return freeze.math_reference(
            CharacterTokenizer(),
            {"a": [[len(prompt), len(ids)]], "b": base64.b64encode(ids.tobytes()).decode()},
        )

    ((start, end),) = extract(reply)
    assert (prompt + reply)[start:end] == r"\boxed{\frac{3}{2}}"
    with pytest.raises(ValueError):
        extract("not closed \\boxed{n")


def test_pinned_file_and_derived_subset_are_both_mandatory(script, tmp_path):
    fetch = script("fetch")
    raw = tmp_path / "x.txt"
    derived = tmp_path / "y.parquet"
    expected = hashlib.sha256(b"a").hexdigest()
    pins = {"spans": {raw.name: expected}, "derived": {derived.name: expected}}
    raw.write_bytes(b"a")
    derived.write_bytes(b"a")
    fetch.verify_local(tmp_path, pins)
    derived.write_bytes(b"b")
    with pytest.raises(ValueError):
        fetch.verify_local(tmp_path, pins)


def test_pinned_retrieval_shard_replays_offline(script, tmp_path):
    """The archived BM25 inputs use file-level hashes instead of raw span pins."""
    fetch = script("fetch")
    path = tmp_path / "shard.parquet"
    path.write_bytes(b"offline")
    sha = fetch.sha(path)
    spec = dict(repo="test", revision="v", path=path.name, size=7, sha256=sha)
    receipt = dict(request={**spec, "span": [0, 7]}, received_sha256=sha)
    path.with_suffix(".parquet.receipt.json").write_text(json.dumps(receipt))
    fetch.fetch(spec, 0, 7, path)
    with pytest.raises(ValueError):
        fetch.fetch(spec, 0, 6, path)
    with pytest.raises(ValueError):
        fetch.fetch({**spec, "sha256": "0" * 64}, 0, 7, path)


def test_evidence_restart_binds_shards_and_bank(script, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    ev = script("evidence")
    path = tmp_path / "tiny.parquet"
    sample = " ".join("token" + str(i) for i in range(40))
    pq.write_table(pa.Table.from_pydict({"text": [sample, "no hits"]}), path)
    job = (path, ev.sha(path), tmp_path)
    bank = set(ev.sparse(sample.split()))
    for _ in range(2):
        assert list(ev.collect_hits(bank, [job], 1)) == [(2, sorted(bank))]
    assert list(ev.collect_hits({123}, [job], 1)) == [(2, [])]
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError):
        list(ev.collect_hits(bank, [job], 1))


def test_receipt_binds_physical_resources_scope_and_bundle(script):
    from occ_distill.candidate_b.admission import digest

    source = script("dispatch_receipt")
    observation = dict(
        job_id="abc",
        hostname="lm-mpi-job-abc-mpimaster-0",
        physical_gpu="GPU-test",
        observed_at=1000,
        expires_at=1120,
        queue_checked=True,
        scheduler_enforced=True,
        all_nodes=True,
        all_projects=True,
        all_sessions=True,
        processes_checked=True,
        free_on_allocation=True,
        other_work_on_gpu=0,
        pending_on_gpu=False,
        allocated_or_reserved=["GPU-test"],
        possible_concurrent=[],
        gpu_nodes={"GPU-test": "node-xyz"},
    )
    meta = dict(manifest="a" * 64, release="b" * 64)
    receipt = source.bind(observation, meta, "resume", "lab", 1030)
    plus = source.bind(
        observation,
        {**meta, "profile": "B+", "name": "annekov_sid_noise_test_107"},
        "execute",
        "lab",
        1030,
    )
    assert plus["name"] == "annekov_sid_noise_test_107" and plus["name"] != receipt["name"]
    rank = source.bind(
        observation,
        {**meta, "profile": "B-rank", "name": "annekov_sid_noise_test_108"},
        "execute",
        "lab",
        1030,
    )
    assert rank["name"] == "annekov_sid_noise_test_108" and rank["gpu_sha256"] == plus["gpu_sha256"]
    with pytest.raises(ValueError, match="profile mismatch"):
        source.bind(
            observation, {**meta, "profile": "B+", "name": receipt["name"]}, "execute", "lab", 1030
        )
    assert receipt["gpu_nodes"] == {digest("GPU-test"): digest("node-xyz")}
    assert receipt["release"] == meta["release"] and "node-xyz" not in json.dumps(receipt)
    with pytest.raises(RuntimeError):
        source.bind(observation, meta, "execute", "lab", 1130)
    with pytest.raises(ValueError):
        source.bind({**observation, "gpu_nodes": {"GPU-test": ""}}, meta, "execute", "lab", 1030)


def test_source_tar_roundtrip_and_fail_closed(script, tmp_path):
    import shutil
    import tarfile

    import yaml

    from occ_distill.candidate_b.admission import check_source

    packing = script("bundle")
    files = packing.code_files(WORKTREE, "e" * 64)
    assert all(not k.endswith((".bin", ".pt", ".jsonl", ".safetensors")) for k in files)
    tar = tmp_path / "source.tar"
    first = packing.pack(tar, files)
    assert first == packing.pack(tmp_path / "copy.tar", files)
    unpack = tmp_path / "checkout"
    with tarfile.open(tar, "r:") as archive:
        for member in archive:
            assert member.isfile()
            item = unpack / member.name
            assert unpack in item.resolve().parents
            item.parent.mkdir(parents=True, exist_ok=True)
            item.write_bytes(archive.extractfile(member).read())
    signature = packing.sha(unpack / "source-manifest.json")
    assert check_source(unpack) == signature
    # Cryri passes these patterns to shutil.copytree at every directory level.
    # A top-level "artifacts" exclusion also drops src/occ_distill/artifacts.
    profile = yaml.safe_load((unpack / "cryri_runs/candidate_b.yaml").read_bytes())["container"]
    assert profile["run_from_copy"]
    variant = yaml.safe_load((unpack / "cryri_runs/candidate_b_plus.yaml").read_bytes())
    assert variant["container"]["command"].strip().endswith("--b-plus --execute")
    assert variant["container"]["exclude_from_copy"] == profile["exclude_from_copy"]
    assert variant["cloud"]["n_workers"] == 1
    assert (unpack / "configs/distillation/candidate_b_plus.json").is_file()
    staged = tmp_path / "worker"
    (unpack / "stale.pt").touch()
    shutil.copytree(unpack, staged, ignore=shutil.ignore_patterns(*profile["exclude_from_copy"]))
    assert check_source(staged) == signature
    assert not (staged / "stale.pt").exists()
    (unpack / "src/extra.py").write_text("# unpinned")
    with pytest.raises(RuntimeError):
        check_source(unpack)
    with pytest.raises(ValueError):
        packing.pack(tmp_path / "bad.tar", {"../file": b"sample"})


def test_posthoc_report_binds_archived_scores_and_policy(script, tmp_path):
    from occ_distill.candidate_b import artifacts
    from occ_distill.candidate_b.metrics import PRIMARY, N, compare
    from occ_distill.candidate_b.protocol import fingerprint, sha

    replay = script("compare")
    baseline = {
        k: [dict(id=i, score=0.0, prompt_sha256=f"{i:064x}") for i in range(n)]
        for k, n in N.items()
    }
    rounded = dict.fromkeys(PRIMARY, 0.0)
    strict = {k: [dict(row) for row in baseline[k]] for k in PRIMARY}
    selected = {k: [dict(row) for row in rows] for k, rows in baseline.items()}
    selected["tinyArc"][0]["score"] = 1.0
    assert compare(selected, baseline, rounded)["quality"] == "needs_unrounded_paired_q4"
    run = tmp_path / "run"
    panel = tmp_path / "panel"
    policy = dict(policy="example")
    save = artifacts.atomic
    save(panel / "external.json", dict(scores=rounded))
    save(panel / "baseline.json", baseline)
    save(
        panel / "panel.json",
        dict(files={n: sha(panel / n) for n in ("external.json", "baseline.json")}),
    )
    (panel / "READY").write_text(sha(panel / "panel.json"))
    save(run / "binding.json", dict(panel=sha(panel / "panel.json")))
    save(run / "exports/policy.json", policy)
    for label in ("B-full", "B-auto"):
        dest = run / "runs/evaluation" / label
        save(dest / "binding.json", dict(identity=fingerprint(policy), label=label))
        for k, v in selected.items():
            save(dest / (k + ".json"), dict(records=v))
    artifacts.seal(run)
    save(tmp_path / "reference.json", strict)
    report = replay.recalculate(run, panel, tmp_path / "report.json", tmp_path / "reference.json")
    assert report["B-auto"]["quality"] == "point_estimate_pass"
    strict["tinyArc"][0]["prompt_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="input digests"):
        compare(selected, baseline, rounded, strict)
    with pytest.raises(ValueError, match="published"):
        compare(selected, baseline, {**rounded, "tinyArc": 0.9}, {k: baseline[k] for k in PRIMARY})
    save(run / "exports/policy.json", {"replaced": True})
    with pytest.raises(ValueError, match="checksum"):
        replay.recalculate(run, panel, tmp_path / "second.json")


def test_knowledge_projection_keeps_typed_calls_and_rejects_missing_tools(script):
    d = script("dialogues")

    def tool(name):
        return {
            "function": {
                "name": name,
                "description": "Generic description",
                "parameters": {"properties": {"q": {"type": "string", "description": "query"}}},
            }
        }

    def call(name):
        return {"function": {"name": name, "arguments": {"q": "ticket 417"}}}

    row = {
        "messages": [
            dict(role="system", content="Legacy controller"),
            dict(role="user", content="Where is ticket 417?"),
            dict(
                role="assistant",
                content="Checking",
                tool_calls=[call("search_docs"), call("inspect_ticket")],
            ),
        ],
        "tools": [tool("search_docs"), tool("inspect_ticket"), tool("shell")],
    }
    messages, tools = d.document_action(row)
    assert d.group(tools) == ["inspect_ticket", "search_docs"]
    assert messages[0] == row["messages"][1]
    assert "description" not in tools[0]["function"]
    assert tools[0]["function"]["parameters"]["properties"]["q"] == {"type": "string"}
    assert "description" in row["tools"][0]["function"]
    assert [v["function"]["name"] for v in messages[-1]["tool_calls"]] == [
        "search_docs",
        "inspect_ticket",
    ]
    row["messages"][-1]["tool_calls"].append(call("shell"))
    with pytest.raises(ValueError):
        d.document_action(row)


def test_archives_are_bound_to_each_other_and_receipt(script, tmp_path):
    packing = script("bundle")
    release = b"{}"
    link = hashlib.sha256(release).hexdigest()
    files = packing.code_files(WORKTREE, link)
    data = {"candidate-b-106/release.json": release}
    proof = {
        "manifest": hashlib.sha256(files["source-manifest.json"]).hexdigest(),
        "release": link,
        "source": packing.pack(tmp_path / "source.tar", files),
        "private": packing.pack(tmp_path / "private.tar", data),
    }
    assert packing.verify_package(tmp_path, proof) == proof
    with pytest.raises(ValueError, match="source references"):
        packing.verify_package(tmp_path, {**proof, "release": "0" * 64})
    with (tmp_path / "private.tar").open("ab") as f:
        f.write(b"modified")
    with pytest.raises(ValueError, match="archive size"):
        packing.verify_package(tmp_path, proof)


def test_short_questions_are_also_protected(script):
    gate = script("guard").Lexical(["Fare: 6?"], set(), set())
    assert gate.match(dict(query="FARE 7", turns=[], anchors=[]), "tiny") == "template"
