"""Fetch pinned upstream evaluators and the external assets used by RULER."""

import os
import json
import shutil
import argparse
import subprocess
from pathlib import Path
from urllib.request import urlopen

from occ_distill.runtime.io import sha256, atomic_json
from occ_distill.runtime.paths import ROOT, CONFIG_ROOT, VENDOR_ROOT

REPOSITORIES = {
    "gorilla": "ShishirPatil/gorilla",
    "RULER": "NVIDIA/RULER",
    "tinyBenchmarks": "felipemaiapolo/tinyBenchmarks",
    "BrowseComp-Plus": "texttron/BrowseComp-Plus",
}
WORDS_SHA256 = "affcd6d45fdf3cc843d585c99c97ad615094e760e6c4756b654bab6c73bc2eca"


def download(url, destination):
    temporary = destination.with_suffix(".partial")

    with urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
        shutil.copyfileobj(response, stream)

    temporary.replace(destination)


def checkout(repository, revision, destination):
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"}

    if not (destination / ".git").exists():
        destination.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", str(destination)], check=True, env=env)
        subprocess.run(
            [
                "git",
                "-C",
                str(destination),
                "remote",
                "add",
                "origin",
                f"https://github.com/{repository}.git",
            ],
            check=True,
            env=env,
        )

    current = subprocess.run(
        ["git", "-C", str(destination), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    ).stdout.strip()

    if current == revision:
        return

    if current and current != "HEAD":
        raise RuntimeError(
            f"Vendor revision differs at {destination}. Use a fresh artifact directory."
        )

    subprocess.run(
        ["git", "-C", str(destination), "fetch", "--depth", "1", "origin", revision],
        check=True,
        env=env,
    )
    subprocess.run(
        ["git", "-C", str(destination), "checkout", "--detach", revision], check=True, env=env
    )


def prepare_essays(folder):
    """Use the pinned URL list and upstream HTML extraction and concatenation rules."""
    import html2text
    from bs4 import BeautifulSoup

    renderer = html2text.HTML2Text()
    renderer.ignore_images = True
    renderer.ignore_tables = True
    renderer.escape_all = True
    renderer.reference_links = False
    renderer.mark_code = False
    parts = {"repo": {}, "html": {}}
    sources = []

    for url in (folder / "PaulGrahamEssays_URLs.txt").read_text().splitlines():
        url = url.strip()

        if not url:
            continue
        # The source list contains HTTP URLs. HTTPS avoids HTTP-only proxy restrictions.
        request_url = url.replace("http://www.paulgraham.com/", "https://www.paulgraham.com/")

        with urlopen(request_url, timeout=120) as response:
            payload = response.read()

        if ".html" in url:
            soup = BeautifulSoup(payload.decode("unicode_escape"), "html.parser")
            value = renderer.handle(str(soup.find("font")))
            bucket = "html"
            name = url.rsplit("/", 1)[-1].replace(".html", ".txt")
        else:
            value, bucket, name = payload.decode("utf-8"), "repo", url.rsplit("/", 1)[-1]

        parts[bucket][name] = value
        sources.append(url)

    text = "".join(
        parts[bucket][name] for bucket in ["repo", "html"] for name in sorted(parts[bucket])
    )

    if not text or not parts["repo"] or not parts["html"]:
        raise RuntimeError("The complete RULER essay corpus is required.")

    atomic_json(folder / "PaulGrahamEssays.json", {"text": text})

    return {
        "source_count": len(sources),
        "counts": {key: len(value) for key, value in parts.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ruler-essays", type=Path, help="Restore PaulGrahamEssays.json from a recorded run."
    )
    parser.add_argument("--non-agent", action="store_true")
    args = parser.parse_args()
    repos = REPOSITORIES
    if args.non_agent:
        repos = {name: repo for name, repo in repos.items() if name in {"RULER", "tinyBenchmarks"}}
    lock = json.loads((CONFIG_ROOT / "sources.lock.json").read_text())

    for name, repository in repos.items():
        revision = lock["github"][repository]["revision"]
        checkout(repository, revision, VENDOR_ROOT / name)

    folder = VENDOR_ROOT / "RULER/scripts/data/synthetic/json"
    words = folder / "english_words.json"

    if sha256(words) != WORDS_SHA256:
        revision = lock["github"]["NVIDIA/RULER"]["revision"]
        url = f"https://media.githubusercontent.com/media/NVIDIA/RULER/{revision}/scripts/data/synthetic/json/english_words.json"
        download(url, words)

    if sha256(words) != WORDS_SHA256:
        raise RuntimeError("RULER English word asset failed its SHA256 check.")

    essays = folder / "PaulGrahamEssays.json"
    detail = {}

    if args.ruler_essays:
        shutil.copyfile(args.ruler_essays, essays)
    elif not essays.exists():
        detail = prepare_essays(folder)

    if not json.loads(essays.read_text()).get("text"):
        raise ValueError("The RULER essay corpus is empty.")

    manifest = {
        "repositories": {name: lock["github"][repo]["revision"] for name, repo in repos.items()},
        "ruler_assets": {path.name: sha256(path) for path in [words, essays]},
        "essay_source": detail,
    }
    atomic_json(ROOT / "runs/vendor-manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
