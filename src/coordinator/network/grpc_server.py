"""Coordinator control-plane server and worker client.

The CoordinatorServer is the cluster's brain. Workers REGISTER on startup, then
send periodic HEARTBEATs tagged with their current training step. The
coordinator runs a watchdog that flags any rank whose last heartbeat is older
than a deadline as FAILED, and invokes a user-supplied callback so the
orchestrator can drive recovery (pause survivors, restore from checkpoint,
respawn the dead rank, resume).

Why this models the real thing
------------------------------
At scale, the single most common failure is a node silently dropping off the
network. Detecting that quickly (sub-second) and healing without losing the
whole run is exactly what orchestration platforms like SageMaker HyperPod or
Kubernetes+Kubeflow's training operators exist to do. Heartbeat + deadline +
checkpoint-restore is the canonical recipe.

Transport note
--------------
This uses a threaded raw-socket server rather than gRPC to keep the project
free of protoc codegen and runnable with `python main.py` alone. The message
envelope (network/protocols.py) is structured so that swapping in grpc.aio is a
mechanical change: the service methods map one-to-one to the MsgTypes here.
"""

from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, Optional

from .protocols import Message, MsgType, encode, decode


class NodeState(str, Enum):
    UNKNOWN = "unknown"
    ALIVE = "alive"
    SUSPECT = "suspect"   # one missed deadline; not yet declared dead
    DEAD = "dead"


@dataclass
class _NodeRecord:
    rank: int
    state: NodeState = NodeState.UNKNOWN
    last_seen: float = field(default_factory=time.monotonic)
    last_step: int = -1
    conn: Optional[socket.socket] = None


class CoordinatorServer:
    """Tracks worker liveness and fires a callback when a rank dies.

    Parameters
    ----------
    host, port        : bind address for the control plane
    world_size        : number of worker ranks expected
    heartbeat_timeout : seconds without a heartbeat before a rank is DEAD
    on_failure        : callback(rank:int, last_step:int) invoked once per death
    poll_interval     : watchdog scan period in seconds
    """

    def __init__(self, host: str, port: int, world_size: int,
                 heartbeat_timeout: float = 0.5,
                 on_failure: Optional[Callable[[int, int], None]] = None,
                 poll_interval: float = 0.05):
        self.host = host
        self.port = port
        self.world_size = world_size
        self.heartbeat_timeout = heartbeat_timeout
        self.on_failure = on_failure
        self.poll_interval = poll_interval

        self._nodes: Dict[int, _NodeRecord] = {r: _NodeRecord(rank=r) for r in range(world_size)}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._all_registered = threading.Event()
        self._failed_ranks: set[int] = set()

        self._srv_sock: Optional[socket.socket] = None
        self._accept_thread: Optional[threading.Thread] = None
        self._watchdog_thread: Optional[threading.Thread] = None

        # Detection latency telemetry: death wall-time -> detection wall-time.
        self.detection_latencies: list[float] = []
        self._death_injected_at: Dict[int, float] = {}

    # --- lifecycle ---------------------------------------------------------
    def start(self) -> None:
        self._srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv_sock.bind((self.host, self.port))
        self._srv_sock.listen(self.world_size * 2)
        self._srv_sock.settimeout(0.2)  # so accept loop can check _stop

        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()
        self._watchdog_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
        self._watchdog_thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._srv_sock:
            try:
                self._srv_sock.close()
            except OSError:
                pass
        for rec in self._nodes.values():
            if rec.conn:
                try:
                    rec.conn.close()
                except OSError:
                    pass

    def wait_all_registered(self, timeout: Optional[float] = None) -> bool:
        return self._all_registered.wait(timeout)

    # --- connection handling ----------------------------------------------
    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

    def _handle_conn(self, conn: socket.socket) -> None:
        """One thread per worker connection: process its message stream."""
        conn.settimeout(self.heartbeat_timeout * 4)
        rank = -1
        try:
            while not self._stop.is_set():
                msg = decode(conn)
                rank = msg.rank
                if msg.type == MsgType.REGISTER:
                    self._on_register(rank, conn)
                    conn.sendall(encode(Message(MsgType.REGISTER_ACK, rank=rank)))
                elif msg.type == MsgType.HEARTBEAT:
                    self._on_heartbeat(rank, msg.step)
                    conn.sendall(encode(Message(MsgType.HEARTBEAT_ACK, rank=rank, step=msg.step)))
        except (ConnectionError, OSError):
            # Connection dropped: the watchdog will reconcile state via the
            # last_seen deadline. We don't declare death here directly to keep a
            # single source of truth (the deadline check).
            pass

    # --- state transitions -------------------------------------------------
    def _on_register(self, rank: int, conn: socket.socket) -> None:
        with self._lock:
            rec = self._nodes[rank]
            rec.state = NodeState.ALIVE
            rec.last_seen = time.monotonic()
            rec.conn = conn
            if all(n.state == NodeState.ALIVE for n in self._nodes.values()):
                self._all_registered.set()

    def _on_heartbeat(self, rank: int, step: int) -> None:
        with self._lock:
            rec = self._nodes[rank]
            if rec.state == NodeState.DEAD:
                return  # ignore stragglers from a rank already declared dead
            rec.state = NodeState.ALIVE
            rec.last_seen = time.monotonic()
            rec.last_step = step

    def _watchdog_loop(self) -> None:
        """Periodically declare any rank past its heartbeat deadline DEAD."""
        while not self._stop.is_set():
            now = time.monotonic()
            newly_dead = []
            with self._lock:
                for rec in self._nodes.values():
                    if rec.state in (NodeState.DEAD, NodeState.UNKNOWN):
                        continue
                    age = now - rec.last_seen
                    if age > self.heartbeat_timeout:
                        rec.state = NodeState.DEAD
                        newly_dead.append((rec.rank, rec.last_step))
                        self._failed_ranks.add(rec.rank)
                        # Record detection latency if a death time was injected.
                        if rec.rank in self._death_injected_at:
                            self.detection_latencies.append(now - self._death_injected_at[rec.rank])
            for rank, last_step in newly_dead:
                if self.on_failure:
                    self.on_failure(rank, last_step)
            time.sleep(self.poll_interval)

    # --- helpers for the chaos harness ------------------------------------
    def note_death_injected(self, rank: int) -> None:
        """Record the wall-time a death was injected so detection latency can be
        measured precisely by the chaos test."""
        self._death_injected_at[rank] = time.monotonic()

    def revive(self, rank: int) -> None:
        """Reset a rank to UNKNOWN so a respawned process can re-register."""
        with self._lock:
            rec = self._nodes[rank]
            rec.state = NodeState.UNKNOWN
            rec.conn = None
            self._failed_ranks.discard(rank)

    def alive_ranks(self) -> list[int]:
        with self._lock:
            return [r for r, n in self._nodes.items() if n.state == NodeState.ALIVE]

    def broadcast(self, msg: Message) -> None:
        """Send a control message to every currently-connected worker."""
        with self._lock:
            conns = [(r, n.conn) for r, n in self._nodes.items() if n.conn]
        for rank, conn in conns:
            try:
                conn.sendall(encode(Message(msg.type, rank=rank, step=msg.step, payload=msg.payload)))
            except OSError:
                pass


class WorkerClient:
    """Worker-side control-plane client: registers and heartbeats."""

    def __init__(self, rank: int, coord_host: str, coord_port: int,
                 heartbeat_interval: float = 0.1):
        self.rank = rank
        self.coord_host = coord_host
        self.coord_port = coord_port
        self.heartbeat_interval = heartbeat_interval
        self._sock: Optional[socket.socket] = None
        self._stop = threading.Event()
        self._hb_thread: Optional[threading.Thread] = None
        self._current_step = 0

    def connect(self, retries: int = 100, backoff: float = 0.1) -> None:
        last_err: Optional[Exception] = None
        for _ in range(retries):
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.connect((self.coord_host, self.coord_port))
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._sock = s
                self._sock.sendall(encode(Message(MsgType.REGISTER, rank=self.rank)))
                ack = decode(self._sock)
                assert ack.type == MsgType.REGISTER_ACK
                return
            except (ConnectionError, OSError, AssertionError) as e:
                last_err = e
                time.sleep(backoff)
        raise ConnectionError(f"worker {self.rank} could not reach coordinator: {last_err}")

    def start_heartbeat(self) -> None:
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._hb_thread.start()

    def set_step(self, step: int) -> None:
        self._current_step = step

    def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            try:
                self._sock.sendall(encode(Message(MsgType.HEARTBEAT, rank=self.rank, step=self._current_step)))
                _ = decode(self._sock)  # drain the ack
            except (ConnectionError, OSError):
                break
            time.sleep(self.heartbeat_interval)

    def close(self) -> None:
        self._stop.set()
        if self._sock:
            try:
                self._sock.close()
            except OSError:
                pass
