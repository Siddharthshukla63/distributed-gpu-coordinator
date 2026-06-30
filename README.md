# Distributed GPU Cluster Coordinator

A from-scratch, runnable simulation of the infrastructure that orchestrates
large-model training across a cluster of GPUs — the same class of system behind
**OpenAI's training orchestration**, **AWS SageMaker HyperPod**, and **Meta's
research clusters**.

It is built around three hard problems that real training infrastructure must
solve, each implemented for real (not stubbed):

1. **Collective communication** — a custom **Ring-AllReduce** written in C++ over
   raw POSIX TCP sockets, exposed to Python via pybind11, that synchronises
   gradients across nodes **without a central parameter-server bottleneck**.
2. **Pipeline parallelism** — a **1F1B (one-forward-one-backward)** scheduler that
   splits a model across stages and interleaves micro-batches to keep devices
   busy, with bounded activation memory.
3. **Fault tolerance** — heartbeat-based **failure detection** plus an
   **asynchronous double-buffered checkpointing** engine, so a node can be killed
   mid-run and the cluster detects it in milliseconds and resumes from the last
   checkpoint instead of restarting.

Everything runs on a single CPU machine in a few seconds — the ring still goes
over real TCP, the control plane over real sockets, and checkpoints to a real
object store — so the engineering is genuinely exercised, not mocked.

---

## Why this is not a toy

| Concern | What most projects do | What this does |
|---|---|---|
| Gradient sync | call a framework's `all_reduce` | implement Ring-AllReduce from scratch over raw TCP in C++ |
| Pipeline | run layers sequentially | schedule 1F1B with warmup/steady/cooldown regions and prove the bubble math |
| Checkpointing | `torch.save()` inline (blocks the loop) | double-buffer into RAM, upload on a background thread, with back-pressure |
| Failure | ignore it | heartbeat watchdog detects a SIGKILL'd node sub-deadline and recovers from checkpoint |
| Proof | "it works on my machine" | benchmarks + a chaos harness that kills a live node and measures detection latency |

---

## Architecture

```
                         ┌──────────────────────────────────────┐
                         │        CoordinatorServer             │
                         │  (control plane, raw sockets)        │
                         │  • rank registration                 │
                         │  • heartbeat watchdog (deadline)     │
                         │  • failure callback -> recovery      │
                         └───────────────┬──────────────────────┘
                          heartbeats /   │   FAILURE / RESUME
                          register        │   broadcasts
        ┌───────────────┬─────────────────┼─────────────────┬───────────────┐
        │               │                 │                 │               │
   ┌────▼────┐     ┌────▼────┐       ┌────▼────┐       ┌────▼────┐          │
   │ Rank 0  │     │ Rank 1  │       │ Rank 2  │       │ Rank 3  │   data-parallel
   │ replica │     │ replica │       │ replica │       │ replica │     replicas
   └────┬────┘     └────┬────┘       └────┬────┘       └────┬────┘          │
        │               │                 │                 │               │
        │  each replica runs a 1F1B pipeline across stages: │               │
        │  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐               │
        │  │ stage 0 │->│ stage 1 │->│ stage 2 │->│ stage 3 │  (model split) │
        │  └─────────┘  └─────────┘  └─────────┘  └─────────┘               │
        │                                                                   │
        └───────────────── Ring-AllReduce (C++ / raw TCP) ──────────────────┘
                 gradients flow around the ring: rank r sends only to
                 (r+1)%N and receives only from (r-1+N)%N. Cost per node
                 = 2(N-1) chunk transfers, independent of N.

   Each rank also owns an AsyncCheckpointer:
     train loop ──save()──► [RAM staging buffer] ──background thread──► ObjectStore (S3/MinIO)
                  (~ms, non-blocking)                       (slow upload overlaps compute)
```

### Data plane vs control plane
- **Data plane** (`src/cpp_core`): the bandwidth-critical gradient exchange. Raw
  sockets, binary framing, C++ for tight reduce loops. The GIL is released around
  all blocking I/O so Python-threaded ranks make real progress.
- **Control plane** (`src/coordinator/network`): low-volume coordination
  (who's alive, when to pause/resume). Length-prefixed JSON over sockets — chosen
  for debuggability, since throughput is irrelevant here.

---

## Repository layout

```
distributed-gpu-coordinator/
├── src/
│   ├── cpp_core/                    # native Ring-AllReduce engine
│   │   ├── include/
│   │   │   ├── ring_allreduce.hpp   # ring algorithm interface
│   │   │   └── socket_util.hpp      # RAII TCP socket + framing
│   │   ├── src/
│   │   │   ├── ring_allreduce.cpp   # reduce-scatter + all-gather phases
│   │   │   ├── socket_util.cpp      # POSIX socket implementation
│   │   │   └── bindings.cpp         # pybind11 + NumPy bridge (GIL-aware)
│   │   └── CMakeLists.txt
│   └── coordinator/                 # Python control plane
│       ├── main.py                  # orchestrator / cluster bootstrapper
│       ├── pipeline/
│       │   ├── schedule.py          # 1F1B instruction-stream scheduler
│       │   └── worker.py            # per-stage forward/backward (NumPy MLP)
│       ├── network/
│       │   ├── grpc_server.py       # coordinator + worker, heartbeat watchdog
│       │   └── protocols.py         # framed message envelope
│       └── checkpoint/
│           ├── async_buffer.py      # double-buffered async checkpointer
│           └── s3_uploader.py       # ObjectStore interface + local backend
├── tests/                           # 23 tests: ring correctness, 1F1B, ckpt
├── benchmarks/bench.py              # scaling + speedup measurements
├── scripts/
│   ├── run_cluster.sh               # one-command driver
│   └── chaos_injector.py            # kill a live node, measure recovery
├── configs/cluster_config.yaml      # topology + hyperparameters
├── setup.py                         # builds the C++ extension via pip
├── Makefile
└── .github/workflows/ci.yml         # build + test on py3.9/3.11/3.12
```

---

## Quickstart

```bash
# 1. Build the C++ ring extension and install the package
make build            # or: pip install -e .

# 2. Run the full training simulation (4 ranks, 4-stage pipeline)
make train

# 3. Run the chaos demo: kill a live node and watch it recover
make chaos

# 4. Reproduce the benchmark numbers below
make bench

# 5. Run the test suite
make test
```

---

## Results (reproducible via `make bench` / `make chaos`)

### 1. Ring-AllReduce scales where a parameter server does not

Per-node bytes moved for a 4 MB gradient tensor, vs the volume forced through the
**busiest node** of a naive star (central parameter-server) topology:

| world size | ring: bytes/node/iter | star: bytes through busiest node |
|---:|---:|---:|
| 2 | 4.0 MB | 8.0 MB |
| 4 | 6.0 MB | 24.0 MB |
| 8 | 7.0 MB | 56.0 MB |

The ring's per-node volume approaches a constant (`2·(N-1)/N · tensor`) as N
grows; the star's hot-node volume grows **linearly with N**. That gap is the
entire reason production systems use ring/tree collectives.

### 2. Asynchronous checkpointing keeps the training loop free

Foreground stall (what the loop pays) vs background upload (overlapped with
compute):

| model size | foreground stall | background upload | loop speedup |
|---:|---:|---:|---:|
| 4 MB | 1.0 ms | 24 ms | **24×** |
| 16 MB | 2.8 ms | 63 ms | **23×** |
| 64 MB | 15.5 ms | 218 ms | **14×** |

The loop blocks only long enough to copy weights into a RAM staging buffer; the
slow serialise-and-upload happens on a background thread with bounded
back-pressure.

### 3. 1F1B pipeline bubble shrinks with micro-batch count (S = 4 stages)

| micro-batches | idle (bubble) fraction |
|---:|---:|
| 1 | 75.0% |
| 4 | 42.9% |
| 8 | 27.3% |
| 32 | 8.6% |
| 64 | 4.5% |

Matches the theoretical `(S-1)/(M+S-1)`. 1F1B's bounded activation memory is what
makes a high micro-batch count (and thus a small bubble) affordable.

### 4. Chaos: a killed node is detected and recovered

```
>>> SIGKILL sent to rank2 at its step ~16
<<< coordinator detected rank2 DOWN in 266ms (deadline 300ms)
recovering: respawning rank2, restoring latest checkpoint...
rank2 respawned; latest durable checkpoint = rank2/step_000015.ckpt
rank2 resumed near step 16 (NOT from scratch - recovery worked)
RESULT: PASS
```

---

## Implementation notes (the interesting bits)

**Ring-AllReduce in two phases.** The algorithm splits each gradient tensor into
N chunks and runs `N-1` *reduce-scatter* steps (each node accumulates one chunk
from its left neighbour) followed by `N-1` *all-gather* steps (the fully-reduced
chunks circulate). Total: `2(N-1)` transfers of size `tensor/N` per node —
bandwidth-optimal. See `src/cpp_core/src/ring_allreduce.cpp`.

**Deadlock-free handshake.** Every node simultaneously listens for its left
neighbour and dials its right neighbour. The accept runs on a side thread while
the main thread connects with retry/backoff, so processes can start in any order.
The constructor is exception-safe: if the dial fails, the accept thread is still
joined before the `std::thread` is destroyed (otherwise the C++ runtime calls
`std::terminate`).

**GIL discipline.** The pybind11 layer releases the GIL around every blocking
socket call. Without this, Python threads acting as ring peers in one process
could never run to set up their own endpoints — the handshake would deadlock.

**Double-buffered checkpoints.** `save()` deep-copies state into a staging buffer
(milliseconds) and returns; a daemon thread drains a bounded queue, serialises,
and writes to an `ObjectStore` whose `put` is atomic (temp-file + `os.replace`),
so a crash mid-upload never publishes a partial checkpoint.

**Heartbeat watchdog.** Workers heartbeat every 50 ms; a rank silent past a
300 ms deadline is declared dead by a polling watchdog, which fires a callback the
orchestrator uses to pause survivors, respawn the victim, and resume from the
latest durable checkpoint.

---

## Tech stack

- **C++17** — Ring-AllReduce core, raw POSIX sockets, `std::thread`
- **pybind11** — zero-copy NumPy ↔ C++ bridge, GIL-aware
- **Python 3.9+** — orchestration, 1F1B scheduler, control plane, checkpointing
- **NumPy** — the stand-in model (a small MLP with hand-written backprop)
- **pytest** — 23 tests across multi-process rings, scheduling, and checkpoints
- **GitHub Actions** — build + test matrix on Python 3.9 / 3.11 / 3.12

Swapping the NumPy model for PyTorch, or the `LocalObjectStore` for a boto3-backed
S3 store, are both drop-in: the model is hidden behind the stage worker interface
and the store behind the four-method `ObjectStore` ABC.

---

## Résumé summary

> **Distributed Systems Engineer — GPU Cluster Coordinator**
> - Built a mock multi-node GPU cluster coordinator in **C++ and Python** simulating large-model training orchestration (ring-allreduce, pipeline parallelism, fault tolerance).
> - Implemented a custom **Ring-AllReduce** collective-communication algorithm over raw **C++ TCP sockets** wrapped in **pybind11**, eliminating the central parameter-server bottleneck — verified per-node bandwidth stays ~constant as cluster size grows (4 MB → 7 MB/node from 2 → 8 nodes vs 8 MB → 56 MB for a star topology).
> - Designed a **1F1B pipeline-parallel scheduler** that interleaves micro-batches across 4 stages, cutting pipeline-bubble idle time from 75% to 4.5% as micro-batch count scales, with bounded activation memory.
> - Engineered an **asynchronous double-buffered checkpointing** engine that offloads in-memory tensor snapshots to a background uploader, keeping the training loop **14–24× faster** than inline checkpointing.
> - Built a **chaos-engineering harness** that SIGKILLs a live training node; the heartbeat watchdog detects the failure in **<300 ms** and auto-recovers from the last durable checkpoint without restarting the run.

---

## License

MIT — see [LICENSE](LICENSE).
```
