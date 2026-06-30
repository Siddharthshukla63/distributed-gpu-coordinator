"""Unit tests for the 1F1B pipeline scheduler.

These tests are pure logic (no tensors, no sockets), so they run instantly and
pin down the scheduling invariants that the correctness of the whole pipeline
rests on.
"""

import pytest

from coordinator.pipeline import OneFOneBScheduler, Op, compute_bubble_fraction


def _count(instrs, op):
    return sum(1 for i in instrs if i.op == op)


def test_every_microbatch_forward_and_backward_once_per_stage():
    """Each stage must run exactly M forwards and M backwards, each micro-batch
    appearing once in each direction."""
    S, M = 4, 8
    sched = OneFOneBScheduler(S, M)
    for stage in range(S):
        instrs = sched.schedule_for_stage(stage)
        assert _count(instrs, Op.FORWARD) == M
        assert _count(instrs, Op.BACKWARD) == M
        fwd_ids = sorted(i.micro_batch for i in instrs if i.op == Op.FORWARD)
        bwd_ids = sorted(i.micro_batch for i in instrs if i.op == Op.BACKWARD)
        assert fwd_ids == list(range(M))
        assert bwd_ids == list(range(M))


def test_forward_precedes_its_own_backward_within_stage():
    """A micro-batch's backward can never be scheduled before its forward on the
    same stage (you cannot back-prop something you have not forward-passed)."""
    sched = OneFOneBScheduler(4, 8)
    for stage in range(4):
        instrs = sched.schedule_for_stage(stage)
        first_fwd = {}
        for idx, instr in enumerate(instrs):
            if instr.op == Op.FORWARD:
                first_fwd[instr.micro_batch] = idx
        for idx, instr in enumerate(instrs):
            if instr.op == Op.BACKWARD:
                assert first_fwd[instr.micro_batch] < idx


def test_warmup_depth_decreases_with_stage_index():
    """The deepest stage starts back-prop soonest; stage 0 latest. We measure
    the index of each stage's first BACKWARD: it should strictly increase with
    distance from the last stage, which is what bounds activation memory.

    (Note the leading forward run is warmup + 1, because steady state opens with
    a forward before its paired backward; we therefore assert on the position of
    the first backward, not the raw count of leading forwards.)
    """
    S, M = 4, 8
    sched = OneFOneBScheduler(S, M)
    first_bwd_pos = []
    for stage in range(S):
        instrs = sched.schedule_for_stage(stage)
        pos = next(idx for idx, instr in enumerate(instrs) if instr.op == Op.BACKWARD)
        first_bwd_pos.append(pos)
    # Deepest stage (last) backprops at index 1; stage 0 latest. Strictly
    # decreasing as stage index increases.
    assert first_bwd_pos == sorted(first_bwd_pos, reverse=True)
    assert first_bwd_pos[-1] == 1          # last stage: F0 B0 ...
    assert first_bwd_pos[0] == S           # stage 0: S forwards, then first B


def test_bubble_fraction_formula():
    assert compute_bubble_fraction(1, 8) == 0.0
    # (S-1)/(M+S-1)
    assert compute_bubble_fraction(4, 8) == pytest.approx(3 / 11)
    assert compute_bubble_fraction(4, 100) == pytest.approx(3 / 103)
    # more micro-batches -> smaller bubble
    assert compute_bubble_fraction(4, 100) < compute_bubble_fraction(4, 8)


def test_small_microbatch_count_clamps_warmup():
    """When M < S, warmup must clamp to M so we never schedule phantom forwards."""
    sched = OneFOneBScheduler(num_stages=8, num_micro_batches=2)
    for stage in range(8):
        instrs = sched.schedule_for_stage(stage)
        assert _count(instrs, Op.FORWARD) == 2
        assert _count(instrs, Op.BACKWARD) == 2


def test_invalid_args():
    with pytest.raises(ValueError):
        OneFOneBScheduler(0, 4)
    with pytest.raises(ValueError):
        OneFOneBScheduler(4, 0)
    with pytest.raises(ValueError):
        OneFOneBScheduler(4, 8).schedule_for_stage(5)
