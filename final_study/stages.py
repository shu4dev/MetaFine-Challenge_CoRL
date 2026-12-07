"""Manipulation stages of a T3 / T4 action sequence, from the gripper command and arm motion only.

One definition is shared by the demos (to fit and apply the stage-conditioned prior) and by
policy rollouts (to split smoothness metrics by stage), so no simulator replay is needed.

Actions are ``(T, 8)``: 7 arm-joint deltas and the gripper command (+1 open, -1 closed).
A T3 demo looks like::

    approach (gripper open) -> close -> short stop -> move in and push -> still tail

and a T4 demo repeats approach (open) -> grasp -> transport (closed) -> release three times.

Stages per step:

    0 approach  gripper open (in T3: every step before the first close command)
    1 closed    gripper closed: the press in T3, a transport in T4
    2 idle      after the last arm motion, once the gripper has closed at least once
                (the demo's still tail; about 30% of a T3 demo)

199 of the 200 T3 demos never reopen the gripper, so for them stage 0 is exactly "before the first
close", as in the definition the T3 priors were fitted with. Demo 108 reopens it for 50 steps
(a second approach), which are now stage 0 instead of 1. Every T4 demo has 3 open/closed cycles.
"""

from __future__ import annotations

import numpy as np

STAGE_NAMES = ("approach", "press", "idle")  # stage 1 is the press in T3 and a transport in T4
GRIPPER = 7
# max |joint delta| at or below this counts as "not moving". The T3 demos settle with deltas of
# 1e-3..1e-2 after each segment; with 0.01 the still tail is found in 196 of 200 demos (1e-3: 132).
MOTION_EPS = 1e-2


def first_close(actions: np.ndarray) -> int:
    """Index of the first close command, or ``len(actions)`` if the gripper never closes."""
    closed = np.flatnonzero(np.asarray(actions)[:, GRIPPER] < 0)
    return int(closed[0]) if len(closed) else len(actions)


def step_stages(actions: np.ndarray, motion_eps: float = MOTION_EPS) -> np.ndarray:
    """``(T, 8)`` raw actions -> ``(T,)`` int64 stage per step (see module docstring)."""
    a = np.asarray(actions)
    t = len(a)
    close = first_close(a)
    moving = np.flatnonzero(np.abs(a[:, :GRIPPER]).max(axis=1) > motion_eps)  # strictly above
    last_motion = int(moving[-1]) if len(moving) else -1
    stages = (a[:, GRIPPER] < 0).astype(np.int64)
    stages[max(last_motion + 1, close):] = 2
    return stages


# Look pause (C38H-A2's hinge only, final_study/README.md "C38H-A2"): in Dongheon's T3 look demos the gripper closes
# at the look pose and the arm holds still for 30-37 steps; the other still runs inside the closed stage last 1-4
# steps (350 / 350 demos have exactly one run >= 20). Metrics keep step_stages, so stage 3 never reaches compare.py.
PAUSE_STAGE = 3
PAUSE_MIN = 20


def look_pause_stages(actions: np.ndarray, motion_eps: float = MOTION_EPS, pause_min: int = PAUSE_MIN) -> np.ndarray:
    """``step_stages`` with every still run (all arm deltas <= ``motion_eps``) of >= ``pause_min`` steps inside
    stage 1 relabelled ``PAUSE_STAGE``. Stages 0 and 2 and the moving part of stage 1 are unchanged."""
    a = np.asarray(actions)
    st = step_stages(a, motion_eps)
    still1 = (np.abs(a[:, :GRIPPER]).max(axis=1) <= motion_eps) & (st == 1)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], still1.astype(np.int8), [0]])))
    for s, e in zip(edges[::2], edges[1::2]):
        if e - s >= pause_min:
            st[s:e] = PAUSE_STAGE
    return st


STAGE_RULES = {"gripper": step_stages, "look_pause": look_pause_stages}


def gripper_segments(actions: np.ndarray) -> list[tuple[str, int, int]]:
    """Maximal runs of one gripper command: ``[("open" | "closed", start, end), ...]``, end exclusive.

    A T4 demo gives open, closed, open, closed, open, closed, open: three approaches (each ending in a
    close), three transports and a final retreat."""
    closed = np.asarray(actions)[:, GRIPPER] < 0
    if len(closed) == 0:
        return []
    cuts = np.flatnonzero(np.diff(closed.astype(np.int8))) + 1
    bounds = np.concatenate([[0], cuts, [len(closed)]])
    return [("closed" if closed[s] else "open", int(s), int(e)) for s, e in zip(bounds[:-1], bounds[1:])]
