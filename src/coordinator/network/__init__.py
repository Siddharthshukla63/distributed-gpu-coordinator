"""Control plane: rank registration, heartbeats, and failure detection.

The data plane (gradient exchange) is the C++ ring in gpucoord_core. This
package is the *control* plane: a lightweight coordinator that tracks which
ranks are alive, detects a missing heartbeat within a deadline, and notifies
the orchestrator so it can trigger recovery.
"""

from .protocols import Message, MsgType, encode, decode
from .grpc_server import CoordinatorServer, WorkerClient, NodeState

__all__ = [
    "Message",
    "MsgType",
    "encode",
    "decode",
    "CoordinatorServer",
    "WorkerClient",
    "NodeState",
]
