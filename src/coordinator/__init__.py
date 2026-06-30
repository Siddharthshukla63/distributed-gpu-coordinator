"""distributed-gpu-coordinator: a mock multi-node GPU cluster coordinator.

Subpackages
-----------
pipeline   : 1F1B pipeline-parallel scheduler and per-stage worker.
network    : gRPC control plane (heartbeats, rank registration, failure detect).
checkpoint : asynchronous double-buffered checkpointing to an object store.

The native collective-communication engine lives in the separately-compiled
`gpucoord_core` extension module (see src/cpp_core).
"""

__version__ = "0.1.0"
