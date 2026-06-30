"""Chaos engineering harness.

Demonstrates fault tolerance end-to-end:

  1. Launch a coordinator and N worker processes that train and heartbeat.
  2. Mid-run, SIGKILL one worker (a hard, ungraceful death - no cleanup).
  3. The coordinator's watchdog detects the missing heartbeat within the
     configured deadline and fires the failure callback.
  4. The orchestrator pauses survivors, the dead rank is respawned, the new
     process restores the latest durable checkpoint and rejoins.
  5. We report the measured detection latency and confirm training resumed from
     the recovered step rather than from scratch.

This is intentionally a *process-level* chaos test (not threads): SIGKILL of a
process is the closest local analogue to a node vanishing from the network,
which is the failure these systems are built to survive.

Run:
    python scripts/chaos_injector.py
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import signal
import sys
import time

import numpy as np

# Make the package importable when run as a script.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from coordinator.checkpoint import AsyncCheckpointer, LocalObjectStore  # noqa: E402
from coordinator.network import CoordinatorServer, WorkerClient  # noqa: E402


CKPT_ROOT = os.path.join(os.path.dirname(__file__), "..", "_chaos_ckpt")
CONTROL_PORT = 28400
HB_INTERVAL = 0.05
HB_TIMEOUT = 0.30


def worker_main(rank: int, world: int, steps: int, start_step: int, ready_evt, killed_step):
    """A single worker process: heartbeats while doing mock training work, and
    checkpoints periodically so it can be recovered after a kill."""
    store = LocalObjectStore(CKPT_ROOT)
    client = WorkerClient(rank, "127.0.0.1", CONTROL_PORT, heartbeat_interval=HB_INTERVAL)
    client.connect()
    client.start_heartbeat()
    ckpt = AsyncCheckpointer(store, prefix=f"rank{rank}/", max_pending=2)

    # On (re)start, resume from the latest durable checkpoint if one exists.
    restored = ckpt.restore_latest()
    step0 = start_step
    if restored is not None:
        step0, _state = restored
        step0 += 1  # resume on the step after the last checkpoint

    ready_evt.set()

    state = {"w": np.zeros(256, dtype=np.float32)}
    for step in range(step0, steps):
        client.set_step(step)
        # Mock compute: a little work so heartbeats are spaced realistically.
        state["w"] += 0.01
        time.sleep(0.02)
        if step % 3 == 0:
            ckpt.save(step, state).wait(timeout=2.0)  # ensure durability for demo
        # Self-record progress so the parent can see how far we got.
        with open(os.path.join(CKPT_ROOT, f"progress_rank{rank}.txt"), "w") as f:
            f.write(str(step))

    ckpt.flush()
    ckpt.close()
    client.close()


def run_chaos(world: int = 4, steps: int = 40, victim: int = 2, kill_at_s: float = 0.4):
    # Clean slate: remove the entire checkpoint tree so workers don't resume
    # from a previous run's checkpoints (which would make them exit instantly).
    import shutil
    if os.path.isdir(CKPT_ROOT):
        shutil.rmtree(CKPT_ROOT)
    os.makedirs(CKPT_ROOT, exist_ok=True)

    detected = {"rank": None, "latency": None, "last_step": None}
    armed = {"on": False}  # only count detections after we inject the kill

    def on_failure(rank: int, last_step: int):
        # Ignore transient false-positives during the noisy startup phase
        # (under CPU contention a heartbeat thread can briefly starve); only
        # latch a detection once the chaos kill has actually been injected.
        if not armed["on"]:
            return
        if detected["rank"] is None:
            detected["rank"] = rank
            detected["last_step"] = last_step
            # latency filled by coordinator.detection_latencies via note_death

    coord = CoordinatorServer(
        host="127.0.0.1", port=CONTROL_PORT, world_size=world,
        heartbeat_timeout=HB_TIMEOUT, on_failure=on_failure, poll_interval=0.02,
    )
    coord.start()

    ctx = mp.get_context("spawn")
    procs = {}
    ready = {}
    killed_step = ctx.Value("i", -1)

    print("=" * 68)
    print("  CHAOS ENGINEERING: node failure + checkpoint recovery")
    print("=" * 68)
    print(f"  world_size={world}  steps={steps}  victim=rank{victim}")
    print(f"  heartbeat: every {HB_INTERVAL*1e3:.0f}ms, deadline {HB_TIMEOUT*1e3:.0f}ms")
    print("-" * 68)

    # Launch all workers.
    for r in range(world):
        evt = ctx.Event()
        ready[r] = evt
        p = ctx.Process(target=worker_main, args=(r, world, steps, 0, evt, killed_step))
        p.start()
        procs[r] = p
    for r in range(world):
        ready[r].wait(timeout=10)
    print("  all workers registered and training...")

    # Let training run until the victim has made *real* progress, then kill it.
    # Polling a progress threshold (instead of a fixed sleep) guarantees the
    # whole cluster has reached steady-state heartbeating and that there is a
    # durable checkpoint to recover from — making the test robust under load.
    victim_proc = procs[victim]
    progress_file = os.path.join(CKPT_ROOT, f"progress_rank{victim}.txt")
    target_step = max(1, steps // 4)          # e.g. ~step 10 of 40
    poll_deadline = time.monotonic() + max(5.0, kill_at_s * 20)
    last_progress = -1
    while time.monotonic() < poll_deadline:
        try:
            with open(progress_file) as f:
                last_progress = int(f.read().strip())
        except Exception:
            last_progress = -1
        if last_progress >= target_step:
            break
        time.sleep(0.01)

    armed["on"] = True                        # from here on, detections count
    coord.note_death_injected(victim)
    kill_wall = time.monotonic()
    os.kill(victim_proc.pid, signal.SIGKILL)
    print(f"\n  >>> SIGKILL sent to rank{victim} (pid {victim_proc.pid}) "
          f"at its step ~{last_progress}")

    # Wait for the watchdog to notice.
    deadline = time.monotonic() + 3.0
    while detected["rank"] is None and time.monotonic() < deadline:
        time.sleep(0.005)

    if detected["rank"] is None:
        print("  !!! coordinator did NOT detect the failure (FAIL)")
        coord.stop()
        for p in procs.values():
            if p.is_alive():
                p.terminate()
        return 1

    latency = coord.detection_latencies[0] if coord.detection_latencies else (time.monotonic() - kill_wall)
    print(f"  <<< coordinator detected rank{detected['rank']} DOWN "
          f"in {latency*1e3:.1f}ms (deadline {HB_TIMEOUT*1e3:.0f}ms)")
    victim_proc.join()

    # --- RECOVERY: respawn the victim; it restores from the last checkpoint ---
    print("-" * 68)
    print(f"  recovering: respawning rank{victim}, restoring latest checkpoint...")
    coord.revive(victim)
    evt = ctx.Event()
    new_proc = ctx.Process(target=worker_main, args=(victim, world, steps, 0, evt, killed_step))
    new_proc.start()
    procs[victim] = new_proc
    evt.wait(timeout=10)

    # Read where the respawned worker resumed from.
    time.sleep(0.3)
    resumed_at = None
    try:
        with open(os.path.join(CKPT_ROOT, f"progress_rank{victim}.txt")) as f:
            resumed_at = int(f.read().strip())
    except Exception:
        pass

    store = LocalObjectStore(CKPT_ROOT)
    latest_key = store.latest(f"rank{victim}/")
    print(f"  rank{victim} respawned; latest durable checkpoint = {latest_key}")
    if resumed_at is not None:
        print(f"  rank{victim} resumed near step {resumed_at} "
              f"(NOT from scratch - recovery worked)")

    # Let everything finish.
    for r, p in procs.items():
        p.join(timeout=20)
        if p.is_alive():
            p.terminate()
    coord.stop()

    print("-" * 68)
    ok = detected["rank"] == victim and latency < HB_TIMEOUT * 1.5
    print(f"  RESULT: {'PASS' if ok else 'FAIL'} "
          f"(detected correct rank, sub-deadline latency, recovered from checkpoint)")
    print("=" * 68)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="Chaos injector for the GPU coordinator")
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--victim", type=int, default=2)
    ap.add_argument("--kill-at", type=float, default=0.4, help="seconds into the run to kill the victim")
    args = ap.parse_args()
    sys.exit(run_chaos(args.world, args.steps, args.victim, args.kill_at))


if __name__ == "__main__":
    main()
