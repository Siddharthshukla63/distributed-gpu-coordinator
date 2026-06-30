"""Asynchronous double-buffered checkpointing.

The problem
-----------
Serialising a multi-gigabyte model and pushing it to remote storage is slow
(disk + network bound). Doing it inline stalls the training loop for the entire
duration of the write, wasting expensive accelerator time.

The technique
-------------
Double buffering. When a checkpoint is triggered, we take a *fast* in-memory
snapshot of the tensors (a deep copy into a staging buffer, which is bounded by
memory bandwidth and completes in milliseconds) and immediately hand control
back to the training loop. A dedicated background thread then drains the
staging buffer at its leisure: serialise -> upload -> mark complete. Training
never blocks on I/O.

Two extra guarantees:

  * Bounded staging. At most `max_pending` snapshots may be queued. If the
    uploader falls behind, the next snapshot blocks (back-pressure) rather than
    letting memory grow without bound. This mirrors how real systems cap the
    number of in-flight checkpoints.

  * Crash consistency. Uploads go to an ObjectStore whose `put` is atomic
    (temp-file + rename), so a crash during upload never publishes a partial
    checkpoint. Recovery always reads a fully-written blob via `latest()`.

This module is framework-agnostic: a "model state" is just a dict of NumPy
arrays. The training loop calls `save(step, state)` and keeps going.
"""

from __future__ import annotations

import io
import threading
import queue
import time
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from .s3_uploader import ObjectStore


@dataclass
class CheckpointHandle:
    """Returned by save(); lets the caller await durability if it ever needs to."""
    step: int
    key: str
    _event: threading.Event = field(default_factory=threading.Event)

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Block until this checkpoint is durably stored. Returns True on success."""
        return self._event.wait(timeout)

    @property
    def is_durable(self) -> bool:
        return self._event.is_set()


# A unit of work on the background queue: the staged copy plus its handle.
@dataclass
class _StagedCheckpoint:
    step: int
    state: Dict[str, np.ndarray]
    handle: CheckpointHandle


class AsyncCheckpointer:
    """Non-blocking checkpoint writer with a single background uploader thread.

    Parameters
    ----------
    store       : ObjectStore to persist into
    prefix      : key prefix, e.g. "rank0/"
    max_pending : staging-queue depth (back-pressure threshold)
    """

    def __init__(self, store: ObjectStore, prefix: str = "", max_pending: int = 2):
        self.store = store
        self.prefix = prefix
        self._q: "queue.Queue[Optional[_StagedCheckpoint]]" = queue.Queue(maxsize=max_pending)
        self._stop = threading.Event()

        # Telemetry for benchmarks: how long the foreground snapshot took vs the
        # background upload, proving the loop isn't paying the I/O cost.
        self.last_stage_seconds: float = 0.0
        self.last_upload_seconds: float = 0.0
        self.checkpoints_written: int = 0

        self._worker = threading.Thread(target=self._run, name="ckpt-uploader", daemon=True)
        self._worker.start()

    # --- foreground API ----------------------------------------------------
    def save(self, step: int, state: Dict[str, np.ndarray]) -> CheckpointHandle:
        """Snapshot `state` and queue it for background upload. Fast: returns as
        soon as the in-memory copy is made (plus any back-pressure wait)."""
        t0 = time.perf_counter()
        # Deep copy so subsequent in-place training updates don't corrupt the
        # snapshot while it sits in the queue.
        staged = {k: np.array(v, copy=True) for k, v in state.items()}
        self.last_stage_seconds = time.perf_counter() - t0

        key = f"{self.prefix}step_{step:06d}.ckpt"
        handle = CheckpointHandle(step=step, key=key)
        # Blocks only if the uploader is >= max_pending behind (back-pressure).
        self._q.put(_StagedCheckpoint(step, staged, handle))
        return handle

    def flush(self, timeout: Optional[float] = None) -> None:
        """Block until every queued checkpoint is durably written."""
        self._q.join()  # waits for task_done on all items
        _ = timeout  # (kept for API symmetry; join has no native timeout)

    def close(self) -> None:
        """Stop the worker after draining outstanding work."""
        self._q.join()
        self._stop.set()
        self._q.put(None)  # poison pill to unblock the worker's get()
        self._worker.join(timeout=5.0)

    # --- background worker -------------------------------------------------
    def _serialize(self, state: Dict[str, np.ndarray]) -> bytes:
        """Pack a state dict into a single bytes blob via np.savez."""
        buf = io.BytesIO()
        np.savez(buf, **state)
        return buf.getvalue()

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:  # poison pill
                self._q.task_done()
                break
            try:
                t0 = time.perf_counter()
                blob = self._serialize(item.state)
                self.store.put(
                    item.handle.key,
                    blob,
                    metadata={"step": item.step, "bytes": len(blob), "ts": time.time()},
                )
                self.last_upload_seconds = time.perf_counter() - t0
                self.checkpoints_written += 1
                item.handle._event.set()  # mark durable
            except Exception as exc:  # noqa: BLE001 - surface but keep the thread alive
                # In a real system this would feed a metrics counter / alert.
                print(f"[ckpt-uploader] upload of step {item.step} failed: {exc}")
            finally:
                self._q.task_done()

    # --- recovery ----------------------------------------------------------
    def restore_latest(self) -> Optional[tuple]:
        """Load the most recent durable checkpoint. Returns (step, state) or None.

        Used by the fault-tolerance path: after a node dies and respawns, it
        calls this to resume from the last consistent step instead of restarting
        from scratch.
        """
        key = self.store.latest(self.prefix)
        if key is None:
            return None
        blob = self.store.get(key)
        with np.load(io.BytesIO(blob)) as npz:
            state = {k: npz[k] for k in npz.files}
        # Recover the step from the key name.
        digits = "".join(c for c in key if c.isdigit())
        step = int(digits) if digits else -1
        return step, state
