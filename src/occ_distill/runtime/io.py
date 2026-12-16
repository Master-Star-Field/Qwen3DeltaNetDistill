"""Atomic, thread-safe JSON publication and streaming file hashes."""

import os
import json
import time
import uuid
import hashlib
import threading
from pathlib import Path

# Windows can delay releasing the destination handle even after another writer
# has finished os.replace. Keep the lock local to publication, never encoding.
_PUBLISH = threading.Lock()


def _publish(temporary, path):
    if os.name != "nt":
        temporary.replace(path)
        return
    with _PUBLISH:
        for attempt in range(10):
            try:
                temporary.replace(path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(min(0.002 * 2**attempt, 0.1))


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
        _publish(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)

    return digest.hexdigest()
