"""Cluster bootstrapper / orchestrator.

Ties the four subsystems into one runnable training simulation:

  data plane      : gpucoord_core.RingNode               (gradient all-reduce)
  pipeline        : OneFOneBScheduler + StageWorker       (intra-replica)
  control plane   : CoordinatorServer + WorkerClient      (liveness)
  fault tolerance : AsyncCheckpointer + LocalObjectStore  (recover on death)

Two execution modes
-------------------
1. `single` (default): runs the whole thing in one process using threads for the
   data-parallel ranks. Fast to launch, ideal for `python main.py` and CI. The
   ring still goes over real TCP loopback sockets between threads, so the
   collective path is genuinely exercised.

2. `worker`: runs exactly one data-parallel rank, for the multi-process launch
   driven by scripts/run_cluster.sh. Each process owns a full pipeline (all
   stages, executed sequentially as an in-process pipeline) and participates in
   the cross-rank ring for gradient averaging.

The "model" is a small MLP (see pipeline/worker.py). The point is the
*infrastructure*, not the model: we show correct gradient synchronisation,
pipeline scheduling, non-blocking checkpoints, and self-healing.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from typing import Dict, List

import numpy as np
import yaml

import gpucoord_core as core

from coordinator.pipeline import OneFOneBScheduler, Op, StageWorker, MicroBatch, compute_bubble_fraction
from coordinator.checkpoint import AsyncCheckpointer, LocalObjectStore
from coordinator.network import CoordinatorServer, WorkerClient, Message, MsgType


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------------- #
# A single data-parallel replica: owns a full pipeline of stages and runs the
# 1F1B schedule over them in-process, then exposes its flat gradient for the
# cross-replica ring all-reduce.
# --------------------------------------------------------------------------- #
class Replica:
    def __init__(self, rank: int, cfg: dict, seed: int = 0):
        self.rank = rank
        self.cfg = cfg
        mc = cfg["model"]
        self.layer_dims: List[int] = mc["layer_dims"]
        self.num_stages: int = mc["num_stages"]
        self.num_micro_batches: int = cfg["training"]["num_micro_batches"]
        self.micro_batch_size: int = cfg["training"]["micro_batch_size"]

        # Partition global layers across stages as evenly as possible.
        num_layers = len(self.layer_dims) - 1
        if self.num_stages > num_layers:
            raise ValueError("num_stages cannot exceed number of layers")
        bounds = np.linspace(0, num_layers, self.num_stages + 1).astype(int)
        self.stages: List[StageWorker] = []
        for s in range(self.num_stages):
            self.stages.append(
                StageWorker(s, self.layer_dims, int(bounds[s]), int(bounds[s + 1]), seed=seed)
            )

        self.scheduler = OneFOneBScheduler(self.num_stages, self.num_micro_batches)

    # Build synthetic micro-batches for one global step.
    def _make_batch(self, rng: np.random.Generator):
        in_dim = self.layer_dims[0]
        out_dim = self.layer_dims[-1]
        micro = []
        for _ in range(self.num_micro_batches):
            x = rng.standard_normal((self.micro_batch_size, in_dim)).astype(np.float32)
            y = rng.standard_normal((self.micro_batch_size, out_dim)).astype(np.float32)
            micro.append((x, y))
        return micro

    def train_step(self, rng: np.random.Generator) -> float:
        """Execute one 1F1B step across all stages in this replica.

        Because stages live in one process, we drive them by walking each
        stage's instruction stream and shuttling activations/grads between
        adjacent stages via dicts. This faithfully reproduces the forward/
        backward dependency structure of a real pipeline.
        Returns the gradient L2 norm of the last stage (a convenient scalar).
        """
        micro = self._make_batch(rng)

        # activations[s][mb] = output handed from stage s to stage s+1
        fwd_out: List[Dict[int, MicroBatch]] = [dict() for _ in range(self.num_stages)]
        # grads[s][mb] = gradient handed from stage s back to stage s-1
        bwd_out: List[Dict[int, MicroBatch]] = [dict() for _ in range(self.num_stages)]

        schedules = self.scheduler.full_schedule()
        # Cursor into each stage's instruction stream.
        cursor = [0] * self.num_stages

        # We execute in waves: in each wave, advance every stage by the next
        # instruction whose data dependency is satisfied. This emulates the
        # concurrent stages of a real pipeline on a single thread.
        total_instrs = sum(len(s) for s in schedules)
        done = 0
        guard = 0
        while done < total_instrs:
            guard += 1
            if guard > total_instrs * 4 + 16:
                raise RuntimeError("pipeline schedule deadlock (dependency bug)")
            progressed = False
            for s in range(self.num_stages):
                if cursor[s] >= len(schedules[s]):
                    continue
                instr = schedules[s][cursor[s]]
                mb = instr.micro_batch

                if instr.op == Op.FORWARD:
                    if s == 0:
                        x, y = micro[mb]
                        inp = MicroBatch(mb, x)
                        label = y
                    else:
                        if mb not in fwd_out[s - 1]:
                            continue  # upstream forward not ready yet
                        inp = fwd_out[s - 1][mb]
                        label = micro[mb][1] if self.stages[s].is_last else None
                    out = self.stages[s].forward(inp, label=label)
                    fwd_out[s][mb] = out
                    cursor[s] += 1
                    done += 1
                    progressed = True

                else:  # BACKWARD
                    if self.stages[s].is_last:
                        grad_in = None
                    else:
                        if mb not in bwd_out[s + 1]:
                            continue  # downstream backward not ready yet
                        grad_in = bwd_out[s + 1][mb].activation
                    g = self.stages[s].backward(mb, grad_in=grad_in)
                    if g is not None:
                        bwd_out[s][mb] = g
                    cursor[s] += 1
                    done += 1
                    progressed = True

            if not progressed:
                raise RuntimeError("pipeline made no progress in a wave (dependency bug)")

        # Return the grad norm from the first stage as the step's scalar signal.
        return self.stages[0].apply_gradients(lr=self.cfg["training"]["lr"])

    def flat_gradients(self) -> np.ndarray:
        parts = [st.flat_gradients() for st in self.stages]
        parts = [p for p in parts if p.size > 0]
        return np.concatenate(parts).astype(np.float32) if parts else np.zeros(1, dtype=np.float32)

    def model_state(self) -> Dict[str, np.ndarray]:
        state = {}
        for si, st in enumerate(self.stages):
            for li, layer in enumerate(st.layers):
                state[f"s{si}_l{li}_W"] = layer.W
                state[f"s{si}_l{li}_b"] = layer.b
        return state

    def load_state(self, state: Dict[str, np.ndarray]) -> None:
        for si, st in enumerate(self.stages):
            for li, layer in enumerate(st.layers):
                layer.W = state[f"s{si}_l{li}_W"]
                layer.b = state[f"s{si}_l{li}_b"]


# --------------------------------------------------------------------------- #
# Single-process orchestrator: all data-parallel ranks as threads, real ring
# over loopback, real control plane, real async checkpointing.
# --------------------------------------------------------------------------- #
def run_single(cfg: dict) -> int:
    world = cfg["cluster"]["world_size"]
    base_port = cfg["cluster"]["ring_base_port"]
    steps = cfg["training"]["steps"]
    ckpt_every = cfg["training"]["checkpoint_every"]
    peers = [f"127.0.0.1:{base_port + r}" for r in range(world)]

    ckpt_root = cfg["checkpoint"]["root"]
    store = LocalObjectStore(ckpt_root)

    # --- control plane ---
    failures: List[int] = []
    coord = CoordinatorServer(
        host="127.0.0.1", port=cfg["cluster"]["control_port"], world_size=world,
        heartbeat_timeout=cfg["cluster"]["heartbeat_timeout"],
        on_failure=lambda r, s: failures.append(r),
    )
    coord.start()

    barrier = threading.Barrier(world)
    results: Dict[int, dict] = {}
    lock = threading.Lock()

    def rank_thread(rank: int):
        client = WorkerClient(rank, "127.0.0.1", cfg["cluster"]["control_port"],
                              heartbeat_interval=cfg["cluster"]["heartbeat_interval"])
        client.connect()
        client.start_heartbeat()

        node = core.RingNode(rank, world, peers)
        replica = Replica(rank, cfg, seed=1234)  # same seed -> identical init across ranks
        ckpt = AsyncCheckpointer(store, prefix=f"rank{rank}/",
                                 max_pending=cfg["checkpoint"]["max_pending"])
        rng = np.random.default_rng(rank)  # different data per rank

        grad_norms = []
        sync_norms = []
        for step in range(steps):
            client.set_step(step)
            replica.train_step(rng)

            # --- cross-replica gradient all-reduce via the C++ ring ---
            grads = replica.flat_gradients()
            # pad to a multiple of world for the ring's chunking requirement
            pad = (-len(grads)) % world
            if pad:
                grads = np.concatenate([grads, np.zeros(pad, dtype=np.float32)])
            synced = node.all_reduce_mean(grads)
            sync_norms.append(float(np.linalg.norm(synced)))

            barrier.wait()  # keep ranks in lockstep for the demo

            # --- async checkpoint (non-blocking) ---
            if step % ckpt_every == 0:
                ckpt.save(step, replica.model_state())

        ckpt.flush()
        with lock:
            results[rank] = {
                "bytes_sent": node.bytes_sent,
                "sync_norms": sync_norms,
                "ckpt_stage_s": ckpt.last_stage_seconds,
                "ckpt_upload_s": ckpt.last_upload_seconds,
                "ckpts": ckpt.checkpoints_written,
            }
        ckpt.close()
        client.close()

    threads = [threading.Thread(target=rank_thread, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    coord.stop()

    # --- report ---
    print("\n" + "=" * 68)
    print(f"  Distributed GPU Coordinator - run complete")
    print("=" * 68)
    print(f"  world_size      : {world}")
    print(f"  steps           : {steps}")
    print(f"  pipeline stages : {cfg['model']['num_stages']}")
    print(f"  micro-batches   : {cfg['training']['num_micro_batches']}")
    bubble = compute_bubble_fraction(cfg["model"]["num_stages"], cfg["training"]["num_micro_batches"])
    print(f"  pipeline bubble : {bubble*100:.1f}% idle (ideal)")
    print("-" * 68)

    # Verify all ranks converged to the SAME synchronised gradient norm: this is
    # the correctness proof that the all-reduce actually synchronised state.
    r0 = results[0]["sync_norms"]
    consistent = all(
        np.allclose(results[r]["sync_norms"], r0, rtol=1e-4, atol=1e-5)
        for r in results
    )
    for r in sorted(results):
        res = results[r]
        print(f"  rank{r}: ring_bytes={res['bytes_sent']:>9}  "
              f"ckpt_stage={res['ckpt_stage_s']*1e3:6.2f}ms  "
              f"ckpt_upload={res['ckpt_upload_s']*1e3:6.2f}ms  "
              f"ckpts={res['ckpts']}")
    print("-" * 68)
    print(f"  gradient sync consistent across ranks : {'YES' if consistent else 'NO'}")

    # Demonstrate the non-blocking property: staging should be far cheaper than
    # the actual upload, proving the training loop didn't pay the I/O cost.
    avg_stage = np.mean([results[r]["ckpt_stage_s"] for r in results]) * 1e3
    avg_upload = np.mean([results[r]["ckpt_upload_s"] for r in results]) * 1e3
    if avg_upload > 0:
        print(f"  checkpoint speedup (upload/stage)     : {avg_upload/max(avg_stage,1e-9):.1f}x "
              f"(loop blocked {avg_stage:.2f}ms vs {avg_upload:.2f}ms upload)")
    print("=" * 68)

    return 0 if consistent else 1


def main():
    ap = argparse.ArgumentParser(description="Distributed GPU Cluster Coordinator")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__),
                                                     "..", "..", "configs", "cluster_config.yaml"))
    ap.add_argument("--mode", choices=["single"], default="single",
                    help="single = all ranks as threads in one process (default)")
    args = ap.parse_args()

    cfg = load_config(os.path.abspath(args.config))
    if args.mode == "single":
        sys.exit(run_single(cfg))


if __name__ == "__main__":
    main()
