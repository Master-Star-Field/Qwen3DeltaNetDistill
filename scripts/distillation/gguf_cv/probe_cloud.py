"""Read only measured storage snapshots for a verified Cryri worker.

The provider exposes a container hostname, not a physical host or Slurm.
Data arrive with experiment receipts. Never open a new remote connection.
"""

import argparse
import json
import re
import time
from pathlib import Path


def probe(node, root, folder):
    if not re.fullmatch("lm-mpi-job-[0-9a-f-]{36}-mpimaster-0", node):
        raise ValueError("unknown worker format")
    p = folder / (node + ".json")
    if p.resolve() != p or not p.is_file():
        raise ValueError("missing worker receipt")
    data = json.loads(p.read_bytes())
    if data["host"] != node or data["root"] != root or data["job"] + "-mpimaster-0" != node:
        raise ValueError("worker has changed")
    size, free, used = data["total"], data["free"], data["used"]
    if not 0 <= free <= size or not 0 <= used <= size or free + used > size:
        raise ValueError("invalid filesystem occupancy")
    measured = data["time"]
    return dict(
        node=node,
        checked_at=measured,
        storage=dict(
            filesystem_total_bytes=size,
            filesystem_free_bytes=free,
            filesystem_used_bytes=used,
            filesystem_scope="shared mount containing the verified Cryri source snapshot",
            project_bytes=data["size"],
            partial=True,
            size_method="snapshot files only, no symlinks or model memory. age in seconds "
            + str(max(0, int(time.time() - measured))),
        ),
        scheduler=dict(
            available=False,
            source="Cryri worker receipt",
            queue_scope="physical host and placement queue not exposed",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--node", required=True)
    parser.add_argument("--project-root", required=True)
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[4] / "report-evidence/annenkov_cv/nodes"
    print(json.dumps(probe(args.node, args.project_root, base)))
