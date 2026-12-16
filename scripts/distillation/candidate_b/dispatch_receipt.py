"""Bind an existing, fresh scheduler observation to one worker. Never requests resources."""

import argparse
import os
import time
from pathlib import Path

from occ_distill.candidate_b.admission import digest, verify
from occ_distill.candidate_b.artifacts import atomic
from occ_distill.candidate_b.protocol import WORKTREE, read
from occ_distill.candidate_b.study import profiles


def bind(observation, bundle, phase, workspace, now):
    _, trial = profiles(bundle.get("profile") == "B+", rank=bundle.get("profile") == "B-rank")
    if (
        bundle.get("profile", "B") != trial["candidate"]
        or bundle.get("name", trial["name"]) != trial["name"]
    ):
        raise ValueError("profile mismatch")
    if not workspace or not isinstance(observation["physical_gpu"], str):
        raise ValueError("missing workspace or physical device")
    # Never infer an unobserved device list or invent a timestamp here.
    g = {
        k: observation[k]
        for k in (
            "job_id",
            "hostname",
            "observed_at",
            "expires_at",
            "all_projects",
            "all_nodes",
            "all_sessions",
            "free_on_allocation",
            "scheduler_enforced",
            "queue_checked",
            "processes_checked",
            "other_work_on_gpu",
            "pending_on_gpu",
        )
    }
    for k in ("allocated_or_reserved", "possible_concurrent"):
        g[k] = []
        for dev in observation[k]:
            if not dev.startswith("GPU-"):
                raise ValueError("use physical GPU identifiers")
            g[k].append(digest(dev))
    g["gpu_nodes"] = {}
    for dev, node in observation["gpu_nodes"].items():
        if not (dev.startswith("GPU-") and isinstance(node, str) and node.strip()):
            raise ValueError("missing physical node for device")
        g["gpu_nodes"][digest(dev)] = digest(node)
    if observation.get("task"):
        g["task"] = observation["task"]
        g["queue"] = observation["queue"]
    if "single_job_approval" in observation:
        g["single_job_approval"] = observation["single_job_approval"]
    g.update(
        name=trial["name"],
        phase=phase,
        manifest=bundle["manifest"],
        release=bundle["release"],
        workspace_sha256=digest(workspace),
        gpu_sha256=digest(observation["physical_gpu"]),
    )
    verify(
        g,
        now=now,
        host=g["hostname"],
        gpu=g["gpu_sha256"],
        name=trial["name"],
        workspace=workspace,
        manifest=bundle["manifest"],
        release=bundle["release"],
        phase=phase,
    )
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--observation", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument(
        "--phase", choices=["train-only", "evaluate", "execute", "resume"], required=True
    )
    p.add_argument("--output", type=Path, required=True)
    arg = p.parse_args()
    path = arg.output.resolve()
    if WORKTREE in path.parents or path.exists():
        raise ValueError("write a fresh receipt outside the repository")
    result = bind(
        read(arg.observation),
        read(arg.bundle),
        arg.phase,
        os.environ["COMET_WORKSPACE"],
        time.time(),
    )
    atomic(path, result)


if __name__ == "__main__":
    main()
