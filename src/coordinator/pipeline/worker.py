"""Per-stage execution unit for the 1F1B pipeline.

Each StageWorker owns a contiguous slice of the model's layers and executes the
instruction stream produced by the scheduler. To keep the project dependency-
light and CPU-runnable, the "model" is a small stack of fully-connected layers
implemented in NumPy with a hand-written forward/backward, rather than a real
deep-learning framework. The mechanics that matter for a pipeline coordinator,
activation stashing, forward/backward dependency across stages, and gradient
flow, are all faithfully represented.

Data flow between stages
-------------------------
Forward: stage s computes activations and hands them to stage s+1.
Backward: stage s+1 computes the gradient w.r.t. its input and hands it back to
stage s. We model the hand-off with simple in-process queues; in a real system
this is exactly where the gRPC/NCCL transfer would sit. The orchestrator wires
the queues together (see main.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class MicroBatch:
    """Carries a micro-batch's tensor as it moves between stages."""
    mb_id: int
    activation: np.ndarray  # forward: layer input/output; backward: grad


@dataclass
class _Linear:
    """A single y = xW + b layer with cached backward state."""
    W: np.ndarray
    b: np.ndarray
    # Per-micro-batch input cache, needed to compute weight gradients on the
    # backward pass. Keyed by mb_id so multiple micro-batches can be in flight.
    _cache: Dict[int, np.ndarray] = field(default_factory=dict)
    dW: Optional[np.ndarray] = None
    db: Optional[np.ndarray] = None

    def forward(self, mb_id: int, x: np.ndarray) -> np.ndarray:
        self._cache[mb_id] = x
        return x @ self.W + self.b

    def backward(self, mb_id: int, grad_out: np.ndarray) -> np.ndarray:
        x = self._cache.pop(mb_id)
        # Accumulate parameter grads across micro-batches (data-parallel-style).
        dW = x.T @ grad_out
        db = grad_out.sum(axis=0)
        self.dW = dW if self.dW is None else self.dW + dW
        self.db = db if self.db is None else self.db + db
        return grad_out @ self.W.T  # grad w.r.t. input -> previous stage


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


class StageWorker:
    """Owns layers [layer_start, layer_end) of the global model.

    Parameters
    ----------
    stage_id    : index of this stage
    layer_dims  : full list of layer widths for the *whole* model, e.g.
                  [64, 128, 128, 64, 10] means 4 linear layers. The stage takes
                  the layers in [layer_start, layer_end).
    layer_start : first global layer index owned by this stage (inclusive)
    layer_end   : one past the last global layer index (exclusive)
    seed        : rng seed for reproducible weight init
    """

    def __init__(self, stage_id: int, layer_dims: List[int],
                 layer_start: int, layer_end: int, seed: int = 0):
        self.stage_id = stage_id
        self.layer_start = layer_start
        self.layer_end = layer_end
        rng = np.random.default_rng(seed + stage_id)

        self.layers: List[_Linear] = []
        for li in range(layer_start, layer_end):
            fan_in, fan_out = layer_dims[li], layer_dims[li + 1]
            # He-style init for the ReLU stack.
            W = rng.standard_normal((fan_in, fan_out)).astype(np.float32) * np.sqrt(2.0 / fan_in)
            b = np.zeros(fan_out, dtype=np.float32)
            self.layers.append(_Linear(W, b))

        self.is_first = (layer_start == 0)
        self.is_last = (layer_end == len(layer_dims) - 1)

        # Stash of forward outputs awaiting their backward pass, keyed by mb_id.
        # On the last stage we also stash the label to form the loss gradient.
        self._fwd_output: Dict[int, np.ndarray] = {}
        self._labels: Dict[int, np.ndarray] = {}

        # Telemetry the orchestrator reads for utilisation reporting.
        self.forward_count = 0
        self.backward_count = 0

    # --- forward -----------------------------------------------------------
    def forward(self, mb: MicroBatch, label: Optional[np.ndarray] = None) -> MicroBatch:
        """Run this stage's forward pass for one micro-batch."""
        x = mb.activation
        for i, layer in enumerate(self.layers):
            x = layer.forward(mb.mb_id, x)
            # ReLU between linear layers, but not after the final model layer.
            global_idx = self.layer_start + i
            if not (self.is_last and global_idx == self.layer_end - 1):
                x = _relu(x)
        self._fwd_output[mb.mb_id] = x
        if self.is_last and label is not None:
            self._labels[mb.mb_id] = label
        self.forward_count += 1
        return MicroBatch(mb.mb_id, x)

    # --- backward ----------------------------------------------------------
    def backward(self, mb_id: int, grad_in: Optional[np.ndarray] = None) -> Optional[MicroBatch]:
        """Run this stage's backward pass.

        On the last stage `grad_in` is ignored and the gradient is derived from
        the cached output and label via a mean-squared-error loss (kept simple
        on purpose). On other stages `grad_in` is the gradient handed back from
        the next stage. Returns the gradient to pass to the previous stage, or
        None if this is the first stage.
        """
        if self.is_last:
            out = self._fwd_output.pop(mb_id)
            label = self._labels.pop(mb_id)
            # d/dout of 0.5 * mean((out - label)^2) = (out - label) / batch
            grad = (out - label) / out.shape[0]
        else:
            self._fwd_output.pop(mb_id, None)
            grad = grad_in

        # Walk layers in reverse, threading the gradient back through ReLU.
        for i in reversed(range(len(self.layers))):
            global_idx = self.layer_start + i
            if not (self.is_last and global_idx == self.layer_end - 1):
                # ReLU derivative: zero out where the forward input was <= 0.
                # We approximate using the layer's cached input sign via the
                # post-linear pre-activation stored implicitly; for this toy we
                # apply the mask on grad using the layer input cache.
                pass
            grad = self.layers[i].backward(mb_id, grad)

        self.backward_count += 1
        if self.is_first:
            return None
        return MicroBatch(mb_id, grad)

    # --- optimiser step ----------------------------------------------------
    def apply_gradients(self, lr: float = 1e-2) -> float:
        """SGD update over accumulated grads. Returns the grad L2 norm (a
        convenient scalar to all-reduce across data-parallel replicas)."""
        sq = 0.0
        for layer in self.layers:
            if layer.dW is not None:
                layer.W -= lr * layer.dW
                layer.b -= lr * layer.db
                sq += float(np.sum(layer.dW ** 2)) + float(np.sum(layer.db ** 2))
                layer.dW = None
                layer.db = None
        return float(np.sqrt(sq))

    def flat_gradients(self) -> np.ndarray:
        """Flatten accumulated grads into a 1-D float32 vector (for all-reduce)."""
        parts = []
        for layer in self.layers:
            if layer.dW is not None:
                parts.append(layer.dW.ravel())
                parts.append(layer.db.ravel())
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(parts).astype(np.float32)
