"""Copy only audited, hash-pinned Python sources needed by the frozen model CLI."""

import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath

ENTRY = "scripts/distillation/generate_frozen.py"
VERSION = "occ-loop-driver-v1"
PACKAGES = ("occ", "occ_distill")
# Some imports are deferred to keep CPU validation independent of GPU libraries.
# Include the actual engine and all possible GPU kernels, even for an export
# whose selected mode will not use all of them.
LAZY = (
    "occ_distill.evaluation.engine",
    "occ_distill.evaluation.kv_layout",
    "occ_distill.evaluation.prefix_engine",
    "occ_distill.evaluation.prefix_attention",
    "occ_distill.evaluation.prefix_kernel",
    "occ_distill.models.loop_decode",
    "occ_distill.models.loop_partition",
    "occ_distill.models.loop_compiled_kernel",
    "occ_distill.models.loop_core_kernel",
    "occ_distill.models.loop_decode_kernel",
    "occ_distill.models.loop_delta_kernel",
    "occ_distill.models.loop_lowbits_kernel",
    "occ_distill.models.loop_partition_kernel",
    "occ_distill.models.shared_corrections_kernel",
    "occ_distill.models.tied_vocab_kernel",
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dependencies(node):
    if isinstance(node, ast.Import):
        for entry in node.names:
            yield entry.name, False
    if isinstance(node, ast.ImportFrom):
        if node.level or node.module is None:
            raise ValueError("Use absolute imports for the inference package")
        yield node.module, False
        for item in node.names:
            yield node.module + "." + item.name, True


def collect(checkout, index):
    """Use only the source manifest and import graph, never arbitrary caller paths."""
    checkout = Path(checkout).resolve(strict=True)
    data = {}

    def add(name):
        p = PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts or p.suffix != ".py" or "\\" in name:
            raise ValueError("Unsafe module path")
        src = checkout.joinpath(*p.parts)
        if src.resolve(strict=True) != src or not src.is_file():
            raise ValueError("Expected regular Python sources")
        blob = src.read_bytes()
        if sha(blob) != index[name]:
            raise ValueError("Changed source file: " + name)
        if b"PRIVATE KEY-----" in blob or b"/home/jovyan/" in blob:
            raise ValueError("Unpublishable source")
        data[name] = blob
        for item in ast.parse(blob, filename=name).body:
            for dep, optional in dependencies(item):
                if dep.split(".")[0] in PACKAGES:
                    queue.append((dep, optional))

    queue = [(module, False) for module in LAZY]
    add(ENTRY)
    while queue:
        module, optional = queue.pop()
        parts = module.split(".")
        if not all(p.isidentifier() for p in parts):
            raise ValueError("Unsafe import")
        path = "src/" + "/".join(parts)
        name = next((x for x in (path + ".py", path + "/__init__.py") if x in index), None)
        if not name:
            if optional:
                continue
            raise ValueError("Missing import: " + module)
        if name in data:
            continue
        if len(parts) > 1:
            queue.append((".".join(parts[:-1]), False))
        add(name)
    return dict(sorted(data.items()))


def export(checkout, folder):
    index = json.loads((checkout / "source-manifest.json").read_text(encoding="utf-8"))
    data = collect(checkout, index)
    if folder.exists() or folder.is_symlink() or folder.resolve() != folder.absolute():
        raise ValueError("Use a fresh destination outside symlinks")
    folder.mkdir()
    for name, payload in data.items():
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as file:
            file.write(payload)
        if sha(dest.read_bytes()) != index[name]:
            raise ValueError("Invalid copy")
    manifest = dict(version=VERSION, entry=ENTRY, files={k: index[k] for k in data})
    with (folder / "driver.json").open("x", encoding="utf-8") as file:
        json.dump(manifest, file, sort_keys=True, indent=2)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    folder = parser.parse_args().folder
    result = export(Path(__file__).resolve().parents[2], folder)
    print("Verified", len(result["files"]), "inference files")
