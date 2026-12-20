"""Atomic, thread-safe JSON publication and streaming file hashes."""

import os
import json
import time
import uuid
import hashlib
from pathlib import Path


def serialize(item):
    if callable(item):
        return item.__module__ + "." + item.__qualname__

    if hasattr(item, "tolist"):
        return item.tolist()

    return str(item)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")

    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=serialize))
        for attempt in range(8):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 7:
                    raise
                time.sleep(0.002 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)

    return digest.hexdigest()
