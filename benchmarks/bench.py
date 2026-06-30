"""Performance benchmarks for the GPU cluster coordinator.

Produces the headline numbers cited in the README:

  1. Ring-AllReduce bandwidth vs world size: confirms per-node transfer volume
     is independent of N (the bandwidth-optimal property), and reports latency.
  2. Ring vs naive star (parameter-server) byte volume at the busiest node.
  3. Async checkpoint speedup: foreground stall time vs full upload time.
  4. Pipeline bubble fraction vs micro-batch count.

Run:
    python benchmarks/bench.py
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import gpucoord_core as core  # noqa: E402
from coordinator.checkpoint import AsyncCheckpointer, LocalObjectStore  # noqa: E402
from coordinator.pipeline import compute_bubble_fraction  # noqa: E402


def _ring_bench_worker(rank, world, peers, n_floats, iters, q):
    node = core.RingNode(rank, world, peers)
    data = np.random.standard_normal(n_floats).astype(np.float32)
    # warmup
    node.all_reduce_mean(data.copy())
    t0 = time.perf_counter()
    for _ in range(iters):
        node.all_reduce_mean(data.copy())
    dt = time.perf_counter() - t0
    q.put((rank, dt / iters, node.bytes_sent // (iters + 1)))


def bench_ring_scaling():
    print("=" * 70)
    print("  1. Ring-AllReduce scaling (tensor = 1M floats = 4 MB)")
    print("=" * 70)
    print(f"  {'world':>6} {'avg_latency':>14} {'bytes/node/iter':>18} {'star_bytes_busiest':>20}")
    print("  " + "-" * 66)
    n_floats = 1_000_000
    iters = 20
    base = 36000
    for world in [2, 4, 8]:
        # round n_floats up to a multiple of world
        nf = n_floats + ((-n_floats) % world)
        peers = [f"127.0.0.1:{base + world * 10 + r}" for r in range(world)]
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        ps = [ctx.Process(target=_ring_bench_worker, args=(r, world, peers, nf, iters, q))
              for r in range(world)]
        for p in ps:
            p.start()
        lat = []
        per_node_bytes = None
        for _ in range(world):
            _, l, b = q.get()
            lat.append(l)
            per_node_bytes = b
        for p in ps:
            p.join()

        # Naive star: the central server receives (N-1) full tensors and sends
        # (N-1) back => 2*(N-1)*tensor bytes pass through the single busiest node.
        tensor_bytes = nf * 4
        star_busiest = 2 * (world - 1) * tensor_bytes
        print(f"  {world:>6} {np.mean(lat)*1e3:>11.2f}ms {per_node_bytes:>18,} {star_busiest:>20,}")
    print("  " + "-" * 66)
    print("  Note: ring per-node bytes stay ~constant as N grows; the star's")
    print("  busiest-node volume grows linearly with N. That's the whole point.")
    print()


def bench_checkpoint_speedup():
    print("=" * 70)
    print("  2. Async checkpoint: foreground stall vs background upload")
    print("=" * 70)
    root = os.path.join(os.path.dirname(__file__), "..", "_bench_ckpt")
    store = LocalObjectStore(root)
    print(f"  {'model_MB':>10} {'fg_stall':>12} {'bg_upload':>12} {'speedup':>10}")
    print("  " + "-" * 50)
    for mb in [4, 16, 64]:
        n = (mb * 1024 * 1024) // 4
        state = {"w": np.random.standard_normal(n).astype(np.float32)}
        ckpt = AsyncCheckpointer(store, prefix=f"bench{mb}/", max_pending=2)
        h = ckpt.save(0, state)
        fg = ckpt.last_stage_seconds
        h.wait(timeout=30)
        bg = ckpt.last_upload_seconds
        ckpt.close()
        speedup = bg / max(fg, 1e-9)
        print(f"  {mb:>10} {fg*1e3:>9.2f}ms {bg*1e3:>9.2f}ms {speedup:>9.1f}x")
    print("  " + "-" * 50)
    print("  The training loop only pays 'fg_stall'; the rest overlaps compute.")
    print()


def bench_pipeline_bubble():
    print("=" * 70)
    print("  3. Pipeline bubble fraction vs micro-batch count (S = 4 stages)")
    print("=" * 70)
    print(f"  {'micro_batches':>14} {'bubble_idle':>14}")
    print("  " + "-" * 32)
    for m in [1, 2, 4, 8, 16, 32, 64]:
        frac = compute_bubble_fraction(4, m)
        bar = "#" * int(frac * 40)
        print(f"  {m:>14} {frac*100:>11.1f}%  {bar}")
    print("  " + "-" * 32)
    print("  More micro-batches -> smaller bubble. 1F1B keeps activation memory")
    print("  bounded so you can afford a high micro-batch count.")
    print()


if __name__ == "__main__":
    bench_ring_scaling()
    bench_checkpoint_speedup()
    bench_pipeline_bubble()
    print("All benchmarks complete.")
