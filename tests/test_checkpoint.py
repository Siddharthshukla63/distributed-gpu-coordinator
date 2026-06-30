"""Tests for the async double-buffered checkpointer and object store."""

import time

import numpy as np
import pytest

from coordinator.checkpoint import AsyncCheckpointer, LocalObjectStore


def test_local_store_roundtrip(tmp_path):
    store = LocalObjectStore(str(tmp_path))
    store.put("a/b.ckpt", b"hello", metadata={"step": 1})
    assert store.get("a/b.ckpt") == b"hello"
    assert "a/b.ckpt" in store.list()
    assert store.list("a/") == ["a/b.ckpt"]


def test_latest_sorts_by_numeric_step(tmp_path):
    store = LocalObjectStore(str(tmp_path))
    for step in [2, 10, 1, 100, 30]:
        store.put(f"r/step_{step:06d}.ckpt", str(step).encode())
    # lexicographic would pick step_000030 over step_000100; numeric must win
    assert store.latest("r/") == "r/step_000100.ckpt"


def test_save_is_nonblocking_and_durable(tmp_path):
    store = LocalObjectStore(str(tmp_path))
    ckpt = AsyncCheckpointer(store, prefix="rank0/", max_pending=4)

    state = {"W": np.random.randn(512, 512).astype(np.float32)}

    t0 = time.perf_counter()
    handle = ckpt.save(step=0, state=state)
    stage_time = time.perf_counter() - t0

    # The foreground save should return quickly: it only copies into RAM.
    assert stage_time < 0.1
    # ...and it should not yet necessarily be durable.
    handle.wait(timeout=5.0)
    assert handle.is_durable

    ckpt.close()
    # Confirm it actually landed in the store and round-trips.
    restored = ckpt.restore_latest()
    assert restored is not None
    step, loaded = restored
    assert step == 0
    assert np.allclose(loaded["W"], state["W"])


def test_snapshot_isolated_from_subsequent_mutation(tmp_path):
    """Mutating the model in place after save() must not corrupt the snapshot."""
    store = LocalObjectStore(str(tmp_path))
    ckpt = AsyncCheckpointer(store, prefix="r/", max_pending=2)

    arr = np.ones(1000, dtype=np.float32)
    state = {"x": arr}
    handle = ckpt.save(step=5, state=state)

    # Immediately mutate the original array.
    arr[:] = 999.0

    handle.wait(timeout=5.0)
    ckpt.close()

    _, loaded = ckpt.restore_latest()
    # The checkpoint must hold the pre-mutation values (all ones).
    assert np.allclose(loaded["x"], 1.0)


def test_restore_latest_empty_returns_none(tmp_path):
    store = LocalObjectStore(str(tmp_path))
    ckpt = AsyncCheckpointer(store, prefix="none/")
    assert ckpt.restore_latest() is None
    ckpt.close()


def test_multiple_checkpoints_keep_latest(tmp_path):
    store = LocalObjectStore(str(tmp_path))
    ckpt = AsyncCheckpointer(store, prefix="r/", max_pending=4)
    for step in range(5):
        ckpt.save(step, {"v": np.full(10, step, dtype=np.float32)})
    ckpt.flush()
    ckpt.close()
    step, loaded = ckpt.restore_latest()
    assert step == 4
    assert np.allclose(loaded["v"], 4.0)
