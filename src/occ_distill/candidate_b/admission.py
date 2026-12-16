"""Worker-side admission for one idle physical device on an existing or new reservation.

The cluster-wide observation comes from the dispatching side, which can see all
our projects. A container's nvidia-smi is not evidence about other reservations.
"""

import os
import re
import time
import socket
import hashlib
import subprocess
from pathlib import Path
from contextlib import contextmanager
from collections import Counter

from .protocol import sha, read


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def physical(path, within=None):
    path = Path(path)
    require(path.resolve(strict=True) == path, "unexpected path redirection")
    if within is not None:
        require(within in path.parents, "path outside allowed work tree")
    return path


def check_source(checkout, *, plus=False):
    """Hash the complete release manifest, not the mutable user checkout."""
    path = physical(checkout / "source-manifest.json")
    files = read(path)
    required = {
        "scripts/distillation/run_candidate_b.sh",
        "src/occ_distill/candidate_b/worker.py",
        "configs/distillation/candidate_b.json",
    }
    if plus:
        required.update(
            {
                "configs/distillation/candidate_b_plus.json",
                "src/occ_distill/candidate_b/study.py",
                "cryri_runs/candidate_b_plus.yaml",
                "configs/distillation/candidate_b_rank.json",
                "src/occ_distill/candidate_b/rank_transfer.py",
            }
        )
    require(required <= set(files), "incomplete source manifest")
    for name, sig in files.items():
        item = physical(checkout / name, checkout)
        require(sha(item) == sig, "modified source file")
    for base in ("src", "scripts/distillation/candidate_b"):
        for f in (checkout / base).rglob("*.py"):
            require(f.relative_to(checkout).as_posix() in files, "unlisted executable module")
    return sha(path)


def check_queue(snapshot, job, name, cwd, task, now):
    require(snapshot["submission"]["job_id"] == job, "reservation changed")
    require(snapshot["status"] == "open" and not snapshot["stop_requested"], "closing reservation")
    require(
        snapshot["deadline"] > now and abs(now - snapshot["worker"]["heartbeat"]) < 100,
        "stale reservation",
    )
    active = [t for t in snapshot["tasks"] if t["status"] == "running"]
    require(
        len(active) == 1 and sum(t["name"] == name for t in snapshot["tasks"]) == 1,
        "not an exclusive serial worker",
    )
    item = active[0]
    require((item["id"], item["name"], item["cwd"]) == (task, name, str(cwd)), "wrong serial task")


def approved_extra_slot(grant, projected, *, gpu, name, phase):
    """A single explicit exception can follow the same job and device across this pair."""
    approval = grant.get("single_job_approval")
    pair = ["annekov_sid_noise_test_107", "annekov_sid_noise_test_108"]
    if (
        not isinstance(approval, dict)
        or phase != "execute"
        or name not in pair
        or len(projected) != 6
        or grant["possible_concurrent"]
        or len(grant["allocated_or_reserved"]) != 6
        or grant.get("task")
    ):
        return False
    # The dispatcher must explicitly bind the exception to all five pre-existing
    # workers, the single new reservation, its assigned GPU and this exact build.
    nodes = grant.get("gpu_nodes", {})
    return (
        len(set(nodes.values())) == 6
        and nodes.get(gpu) == digest(grant["hostname"])
        and approval
        == {
            "members": pair,
            "job_id": grant["job_id"],
            "gpu_sha256": gpu,
            "existing_workers": sorted(v for k, v in nodes.items() if k != gpu),
            "manifest": grant["manifest"],
            "release": grant["release"],
        }
    )


def verify(grant, *, now, host, gpu, name, workspace, manifest, release, phase):
    require(grant["name"] == name and grant["phase"] == phase, "unapproved job or phase")
    require(grant["manifest"] == manifest and grant["release"] == release, "wrong code or inputs")
    require(grant["workspace_sha256"] == digest(workspace), "wrong Comet workspace")
    require(
        grant["hostname"] == host
        and grant["job_id"]
        and host in {prefix + grant["job_id"] + "-mpimaster-0" for prefix in ("", "lm-mpi-job-")},
        "worker mismatch",
    )
    require(
        0 <= now - grant["observed_at"] <= 120 and now < grant["expires_at"],
        "a fresh allocation and process snapshot is required",
    )
    require(
        grant["all_projects"] is True
        and grant["all_nodes"] is True
        and grant["all_sessions"] is True
        and grant["free_on_allocation"] is True
        and grant["scheduler_enforced"] is True
        and grant["processes_checked"] is True
        and grant["queue_checked"] is True,
        "unverified cross-node user limits",
    )
    reserved = set(grant["allocated_or_reserved"])
    projected = reserved.union(grant["possible_concurrent"])
    require(
        gpu == grant["gpu_sha256"]
        and gpu in reserved
        and (
            len(projected) <= 5
            or approved_extra_slot(grant, projected, gpu=gpu, name=name, phase=phase)
        ),
        "unknown physical GPU or cross-node five-card user limit exceeded",
    )
    require(
        all(re.fullmatch("[a-f0-9]{64}", s) for s in projected), "incomplete physical identifiers"
    )
    locations = grant.get("gpu_nodes", {})
    require(
        set(locations) == projected
        and all(re.fullmatch("[a-f0-9]{64}", v) for v in locations.values()),
        "missing physical GPU to node mapping",
    )
    require(
        max(Counter(locations.values()).values()) <= 4, "four-card limit exceeded within one node"
    )
    # Deliberately single-tenant: no projection of co-tenancy duration is needed.
    require(grant["other_work_on_gpu"] == 0 and grant["pending_on_gpu"] is False, "not exclusive")


def nvidia(*args):
    rows = subprocess.check_output(
        ["nvidia-smi", *args, "--format=csv,noheader,nounits"], text=True, timeout=25
    )
    return [r.strip() for r in rows.splitlines() if r.strip()]


def await_grant(allowed, timeout=300):
    """Wait only for the short-lived dispatch receipt, after slow file checks."""
    path = Path(os.environ["OCC_B_GRANT"])
    require(
        path.is_absolute() and allowed in path.parents and ".." not in path.parts,
        "expected a receipt within the allowed work tree",
    )
    end = time.monotonic() + timeout
    if not path.exists():
        print(
            "Inputs verified. Waiting for the dispatch receipt on", socket.gethostname(), flush=True
        )
    while not path.exists():
        remaining = end - time.monotonic()
        require(remaining > 0, "no fresh allocation receipt from dispatch")
        time.sleep(min(2, remaining))
    return physical(path, allowed)


@contextmanager
def exclusive(allowed, series, manifest, release, name, phase):
    import fcntl

    path = await_grant(allowed)
    slot = nvidia("--query-gpu=uuid,name,memory.total,memory.free")
    require(len(slot) == 1, "exactly one visible GPU required")
    uuid, model, total, free = [x.strip() for x in slot[0].split(",")]
    gpu = digest(uuid)
    require(
        uuid.startswith("GPU-")
        and re.search(r"\b[AH]100\b", model)
        and int(total) >= 78000
        and int(free) >= 0.93 * int(total),
        "need an idle 80 GB A100/H100",
    )
    lock = series / (".gpu-serial-" + gpu[:20] + ".lock")
    fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        now = time.time()
        grant = read(path)
        verify(
            grant,
            now=now,
            host=socket.gethostname(),
            gpu=gpu,
            name=name,
            workspace=os.environ["COMET_WORKSPACE"],
            manifest=manifest,
            release=release,
            phase=phase,
        )
        task = os.environ.get("CRYRI_TASK_ID")
        if task or os.environ.get("CRYRI_QUEUE_DIR") or grant.get("task"):
            require(task and task == grant["task"], "unexpected task ID")
            folder = physical(Path(os.environ["CRYRI_QUEUE_DIR"]))
            require(str(folder) == grant["queue"], "wrong dispatch queue")
            check_queue(
                read(physical(folder / "queue.json")), grant["job_id"], name, Path.cwd(), task, now
            )
        require(not nvidia("-i", uuid, "--query-compute-apps=pid"), "GPU occupied")
        yield dict(
            job_id=grant["job_id"],
            task_id=task,
            node=socket.gethostname(),
            gpu_hash=gpu,
            model=model,
            source=manifest,
            data=release,
            checked_at=now,
        )
    finally:
        os.close(fd)
