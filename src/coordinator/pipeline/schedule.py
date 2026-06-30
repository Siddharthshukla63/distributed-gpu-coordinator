"""1F1B (one-forward-one-backward) pipeline-parallel scheduler.

Background
----------
In pipeline parallelism a model's layers are partitioned across S stages
(devices). A batch is split into M micro-batches that flow through the stages
like items on an assembly line. The naive "GPipe" schedule runs *all* forward
passes first, then *all* backward passes; this leaves every stage idle during a
large warmup/cooldown region, the so-called pipeline **bubble**.

The 1F1B schedule interleaves: once the pipeline is full, each stage alternates
one forward and one backward micro-batch. This keeps activation memory bounded
(at most ~S in-flight micro-batches per stage instead of M) and shrinks the
bubble.

What this module produces
-------------------------
A deterministic *instruction stream* per stage: an ordered list of
(op, micro_batch_id) telling the worker exactly what to do and when. The worker
(worker.py) executes the stream; this module is pure scheduling logic with no
tensors involved, which makes it trivially unit-testable.

Bubble accounting
-----------------
With S stages and M micro-batches, the bubble fraction of an ideal pipeline is
(S - 1) / (M + S - 1). 1F1B does not change that ratio versus GPipe for the same
S and M, but it dramatically reduces peak activation memory, which in practice
is what lets you raise M (and thus shrink the bubble) without running out of
memory. We expose the formula so benchmarks can report the idle fraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List


class Op(Enum):
    """A single pipeline operation on one micro-batch."""
    FORWARD = "F"
    BACKWARD = "B"


@dataclass(frozen=True)
class Instruction:
    op: Op
    micro_batch: int  # which micro-batch this op acts on

    def __repr__(self) -> str:  # compact form for schedule dumps: F0, B3, ...
        return f"{self.op.value}{self.micro_batch}"


class OneFOneBScheduler:
    """Generate the 1F1B instruction stream for every stage.

    Parameters
    ----------
    num_stages : number of pipeline stages S (>= 1)
    num_micro_batches : number of micro-batches M (>= 1)
    """

    def __init__(self, num_stages: int, num_micro_batches: int):
        if num_stages < 1:
            raise ValueError("num_stages must be >= 1")
        if num_micro_batches < 1:
            raise ValueError("num_micro_batches must be >= 1")
        self.S = num_stages
        self.M = num_micro_batches

    def schedule_for_stage(self, stage: int) -> List[Instruction]:
        """Return the ordered instruction list for `stage`.

        The structure for stage s (0-indexed) is three regions:

          warmup  : (S - 1 - s) forward-only steps that fill the pipe so this
                    stage has work queued before steady state begins.
          steady  : the remaining forwards, each immediately followed by a
                    backward (the "1F1B" alternation).
          cooldown: the backwards left over after forwards are exhausted.

        The number of warmup forwards a stage does equals its distance from the
        last stage, so the deepest stage (s = S-1) starts its backward soonest.
        """
        if not (0 <= stage < self.S):
            raise ValueError(f"stage {stage} out of range [0, {self.S})")

        S, M = self.S, self.M
        instrs: List[Instruction] = []

        # Warmup forwards: clamp to M in case M < S (very small batch).
        warmup = min(S - 1 - stage, M)

        fwd_done = 0
        bwd_done = 0

        # --- warmup: forwards only ---
        for _ in range(warmup):
            instrs.append(Instruction(Op.FORWARD, fwd_done))
            fwd_done += 1

        # --- steady state: 1 forward then 1 backward, until forwards run out ---
        steady = M - warmup
        for _ in range(steady):
            instrs.append(Instruction(Op.FORWARD, fwd_done))
            fwd_done += 1
            instrs.append(Instruction(Op.BACKWARD, bwd_done))
            bwd_done += 1

        # --- cooldown: drain remaining backwards ---
        while bwd_done < M:
            instrs.append(Instruction(Op.BACKWARD, bwd_done))
            bwd_done += 1

        return instrs

    def full_schedule(self) -> List[List[Instruction]]:
        """Instruction streams for all stages, indexed by stage id."""
        return [self.schedule_for_stage(s) for s in range(self.S)]

    def render_timeline(self) -> str:
        """ASCII Gantt chart of the schedule, one row per stage.

        Useful in the README to *show* the interleaving and the bubble. Each
        column is a logical time slot; an instruction occupies the slot equal
        to its index within the stage stream offset by the stage's start delay.
        This is an idealised view (unit-cost ops) meant for intuition, not
        cycle-accurate simulation.
        """
        sched = self.full_schedule()
        # Stage s starts emitting at time = s (one slot of skew per stage).
        rows = []
        width = self.M * 2 + self.S
        for s in range(self.S):
            row = ["  ."] * width
            t = s
            for instr in sched[s]:
                if t < width:
                    row[t] = f"{instr!r:>3}"
                t += 1
            rows.append(f"stage{s} |" + "".join(row))
        header = "time    " + "".join(f"{i:>3}" for i in range(width))
        return header + "\n" + "\n".join(rows)


def compute_bubble_fraction(num_stages: int, num_micro_batches: int) -> float:
    """Ideal pipeline bubble fraction = (S - 1) / (M + S - 1).

    Returns the fraction of total pipeline time that is idle. Raising M drives
    this toward 0; raising S (without more micro-batches) makes it worse.
    """
    S, M = num_stages, num_micro_batches
    if S == 1:
        return 0.0
    return (S - 1) / (M + S - 1)
