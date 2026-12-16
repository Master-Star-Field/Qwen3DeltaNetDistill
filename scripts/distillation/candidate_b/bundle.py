"""Make separate, reproducible source and private data archives, never upload them."""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path, PurePosixPath

from records import DEFAULT

from occ_distill.candidate_b.artifacts import atomic
from occ_distill.candidate_b.audit import check_files, verify_lock
from occ_distill.candidate_b.protocol import WORKTREE, read, sha
from occ_distill.candidate_b.study import profiles


def pack(target, items):
    tmp = target.with_suffix(".partial")
    hashes = {}
    with tarfile.open(tmp, "w") as tar:
        for name, x in sorted(items.items()):
            if PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts:
                raise ValueError("unsafe archive name")
            entry = tarfile.TarInfo(name)
            entry.mode = 0o700 if name.endswith(".sh") else 0o600
            if isinstance(x, bytes):
                data = x
                hashes[name] = hashlib.sha256(x).hexdigest()
                fp = io.BytesIO(data)
                entry.size = len(data)
            else:
                if x.is_symlink() or not x.is_file():
                    raise ValueError("nonregular input")
                hashes[name] = sha(x)
                fp = x.open("rb")
                entry.size = x.stat().st_size
            with fp:
                tar.addfile(entry, fp)
    with tarfile.open(tmp, "r:") as tar:
        actual = {}
        for item in tar:
            if not item.isfile() or item.name in actual:
                raise ValueError("invalid archive")
            with tar.extractfile(item) as f:
                h = hashlib.sha256()
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(block)
                actual[item.name] = h.hexdigest()
        if actual != hashes:
            raise ValueError("archive readback failed")
    tmp.replace(target)
    return dict(bytes=target.stat().st_size, sha256=sha(target), files=len(items))


def code_files(repo, release):
    files = {}
    patterns = (
        "src/occ_distill/**/*.py",
        "configs/distillation/*.json",
        "scripts/distillation/candidate_b/*.py",
        "scripts/distillation/run_candidate_b.sh",
        "cryri_runs/candidate_b.yaml",
        "cryri_runs/candidate_b_plus.yaml",
        "requirements/distillation-linux.lock",
        "requirements/candidate-b-prepare.txt",
        "docs/candidate-b.md",
        "docs/candidate-b-plus.md",
        "docs/candidate-b-rank.md",
        "pyproject.toml",
        "README.md",
    )
    for pattern in patterns:
        for path in repo.glob(pattern):
            if path.is_file():
                data = path.read_bytes().replace(b"\r\n", b"\n")
                files[path.relative_to(repo).as_posix()] = data
    required = {
        "src/occ_distill/candidate_b/worker.py",
        "configs/distillation/candidate_b.json",
        "scripts/distillation/run_candidate_b.sh",
        "configs/distillation/evaluation_subsets.json",
    }
    if not required <= set(files):
        raise ValueError("incomplete checkout")
    files["release.sha256"] = (release + "\n").encode()
    manifest = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    files["source-manifest.json"] = (json.dumps(manifest, sort_keys=True) + "\n").encode()
    return files


def verify_package(dest, proof):
    """Validate both archives against a trusted out-of-band receipt, without extracting."""
    for category in ("source", "private"):
        path = dest / (category + ".tar")
        expected = proof[category]
        if (
            path.is_symlink()
            or path.stat().st_size != expected["bytes"]
            or sha(path) != expected["sha256"]
        ):
            raise ValueError("archive size or SHA256 mismatch")
        with tarfile.open(path, "r:") as tar:
            names = set()
            for member in tar:
                name = member.name
                parts = PurePosixPath(name).parts
                if (
                    not member.isfile()
                    or name in names
                    or not parts
                    or ".." in parts
                    or str(PurePosixPath(name)) != name
                    or PurePosixPath(name).is_absolute()
                    or "\\" in name
                    or ":" in name
                    or (category == "private") != (parts[0] == "candidate-b-106")
                ):
                    raise ValueError("unexpected member in archive")
                names.add(name)
            if len(names) != expected["files"]:
                raise ValueError("unexpected member count")
            if category == "source":
                body = tar.extractfile("source-manifest.json").read()
                if (
                    proof["manifest"] != hashlib.sha256(body).hexdigest()
                    or set(json.loads(body)) != names - {"source-manifest.json"}
                    or tar.extractfile("release.sha256").read().decode().strip() != proof["release"]
                ):
                    raise ValueError("source references another data release")
            else:
                body = tar.extractfile("candidate-b-106/release.json").read()
                if proof["release"] != hashlib.sha256(body).hexdigest():
                    raise ValueError("data release mismatch")
    return proof


def build(root, dest, repo=WORKTREE, *, plus=False):
    root = root.resolve()
    dest = dest.resolve()
    if dest == repo or repo in dest.parents:
        raise ValueError("keep the private bundle outside Git")
    if plus and (root == dest or root in dest.parents):
        raise ValueError("keep B+ packages outside the original release")
    dest.mkdir(parents=True, exist_ok=True)
    release = sha(root / "release.json")
    parent, trial = profiles(plus)
    verify_lock(root, parent, read(root / "release.json"))
    meta = read(root / "evaluation/panel.json")
    check_files(root / "evaluation", meta["files"])
    corpus = read(root / "frozen/manifest.json")
    data = {"candidate-b-106/release.json": root / "release.json"}
    for sub, keys in (
        ("evaluation", ["panel.json", *meta["files"]]),
        ("frozen", ["manifest.json", *corpus["files"]]),
    ):
        for entry in ("READY", *keys):
            path = root / sub / entry
            if (
                path.resolve().parent != path.absolute().parent
                or Path(entry).is_absolute()
                or ".." in Path(entry).parts
            ):
                raise ValueError("unsafe data path")
            data[f"candidate-b-106/{sub}/{entry}"] = path
    source = code_files(repo, release)
    if plus and not {
        "configs/distillation/candidate_b_plus.json",
        "configs/distillation/candidate_b_rank.json",
        "src/occ_distill/candidate_b/rank_transfer.py",
        "src/occ_distill/candidate_b/study.py",
        "cryri_runs/candidate_b_plus.yaml",
    } <= set(source):
        raise ValueError("incomplete B+ experiment")
    receipt = {
        "release": release,
        "manifest": hashlib.sha256(source["source-manifest.json"]).hexdigest(),
        "source": pack(dest / "source.tar", source),
        "private": pack(dest / "private.tar", data),
    }
    if plus:
        receipt.update(profile=trial["candidate"], name=trial["name"])
        _, ranked = profiles(rank=True)
        atomic(
            dest / "rank-bundle.json",
            dict(receipt, profile=ranked["candidate"], name=ranked["name"]),
        )
    verify_package(dest, receipt)
    atomic(dest / "bundle.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--b-plus", action="store_true")
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--verify-receipt",
        type=Path,
        help="Read only. Verify archives in --output using an original bundle.json.",
    )
    args = parser.parse_args()
    if args.output is None:
        args.output = (DEFAULT.parent / "candidate-b-107" if args.b_plus else DEFAULT) / "package"
    if args.verify_receipt:
        print(verify_package(args.output, read(args.verify_receipt)))
    else:
        print(build(args.root, args.output, plus=args.b_plus))
