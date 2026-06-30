"""Object-store abstraction for checkpoint persistence.

The blueprint calls for pushing checkpoints to S3/MinIO. We define a tiny
`ObjectStore` interface with `put`/`get`/`list`/`latest` and ship a
`LocalObjectStore` that writes to a directory, mimicking object-store semantics
(opaque keys, atomic-ish writes via temp-file-then-rename). Swapping in a real
boto3-backed store is a drop-in replacement: implement the same four methods.

Keeping the interface narrow is deliberate; the rest of the system depends only
on these methods, so the storage backend is a true plug-point.
"""

from __future__ import annotations

import os
import json
import tempfile
from abc import ABC, abstractmethod
from typing import List, Optional


class ObjectStore(ABC):
    """Minimal key/blob store. Keys are strings; values are bytes."""

    @abstractmethod
    def put(self, key: str, data: bytes, metadata: Optional[dict] = None) -> None: ...

    @abstractmethod
    def get(self, key: str) -> bytes: ...

    @abstractmethod
    def list(self, prefix: str = "") -> List[str]: ...

    @abstractmethod
    def latest(self, prefix: str = "") -> Optional[str]:
        """Return the key with the highest embedded step under `prefix`."""
        ...


class LocalObjectStore(ObjectStore):
    """Directory-backed ObjectStore emulating S3/MinIO for local runs.

    Layout: <root>/<key>           -> blob
            <root>/<key>.meta.json -> optional metadata sidecar

    Writes are made atomic with respect to readers by writing to a temp file in
    the same directory and os.replace()-ing it into place (rename is atomic on
    POSIX), so a crash mid-write never leaves a half-written checkpoint that a
    recovery path might pick up.
    """

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)

    def _path(self, key: str) -> str:
        # Keys may contain '/'; treat them as nested paths under root.
        p = os.path.join(self.root, key)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        return p

    def put(self, key: str, data: bytes, metadata: Optional[dict] = None) -> None:
        path = self._path(key)
        d = os.path.dirname(path)
        fd, tmp = tempfile.mkstemp(dir=d)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())  # durability: survive a power loss
            os.replace(tmp, path)     # atomic publish
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        if metadata is not None:
            with open(path + ".meta.json", "w") as f:
                json.dump(metadata, f)

    def get(self, key: str) -> bytes:
        with open(self._path(key), "rb") as f:
            return f.read()

    def list(self, prefix: str = "") -> List[str]:
        out: List[str] = []
        for dirpath, _, files in os.walk(self.root):
            for fn in files:
                if fn.endswith(".meta.json"):
                    continue
                full = os.path.join(dirpath, fn)
                key = os.path.relpath(full, self.root)
                if key.startswith(prefix):
                    out.append(key)
        return sorted(out)

    def latest(self, prefix: str = "") -> Optional[str]:
        keys = self.list(prefix)
        if not keys:
            return None

        # Checkpoint keys look like "<prefix>step_000123.ckpt"; sort by the
        # parsed integer step so step_2 < step_10 (lexicographic would not).
        def step_of(k: str) -> int:
            base = os.path.basename(k)
            digits = "".join(c for c in base if c.isdigit())
            return int(digits) if digits else -1

        return max(keys, key=step_of)
