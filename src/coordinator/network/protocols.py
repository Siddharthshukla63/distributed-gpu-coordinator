"""Control-plane wire protocol.

A deliberately tiny, length-prefixed JSON protocol for coordinator<->worker
messages. JSON keeps the control plane debuggable; the *data* plane (tensor
bytes) uses the binary C++ path where efficiency matters, so there is no
performance reason to hand-roll a binary control format here.

Frame layout on the wire:
    [4-byte big-endian length N][N bytes UTF-8 JSON]

This mirrors the framing used in the C++ socket layer, so the two halves of the
system speak structurally identical envelopes.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Any, Dict


class MsgType(str, Enum):
    REGISTER = "register"          # worker -> coordinator: I exist, here's my rank
    REGISTER_ACK = "register_ack"  # coordinator -> worker: registered, world is ready
    HEARTBEAT = "heartbeat"        # worker -> coordinator: still alive at step S
    HEARTBEAT_ACK = "heartbeat_ack"
    FAILURE = "failure"            # coordinator -> workers: rank R died, pause
    RESUME = "resume"              # coordinator -> workers: recovered, resume at step S
    SHUTDOWN = "shutdown"          # coordinator -> workers: training complete


@dataclass
class Message:
    type: MsgType
    rank: int = -1
    step: int = -1
    payload: Dict[str, Any] | None = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["type"] = self.type.value
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Message":
        return Message(
            type=MsgType(d["type"]),
            rank=d.get("rank", -1),
            step=d.get("step", -1),
            payload=d.get("payload"),
        )


_LEN = struct.Struct(">I")  # 4-byte big-endian unsigned length prefix


def encode(msg: Message) -> bytes:
    body = json.dumps(msg.to_dict()).encode("utf-8")
    return _LEN.pack(len(body)) + body


def decode(sock) -> Message:
    """Read exactly one framed Message from a connected socket.

    Raises ConnectionError if the peer closes mid-frame (used by the
    coordinator as one signal that a worker has died).
    """
    header = _recv_exactly(sock, _LEN.size)
    (length,) = _LEN.unpack(header)
    body = _recv_exactly(sock, length)
    return Message.from_dict(json.loads(body.decode("utf-8")))


def _recv_exactly(sock, n: int) -> bytes:
    chunks = []
    got = 0
    while got < n:
        chunk = sock.recv(n - got)
        if not chunk:
            raise ConnectionError("peer closed connection during frame read")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)
