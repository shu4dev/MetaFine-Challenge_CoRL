"""Evaluation-time gripper latch (diagnostic): once the policy closes the gripper, keep it closed.

The T3 demos never reopen the gripper after closing it (core/skill.py, look/expert.py), but t3_lookc does so in about
half of its episodes, on the way to the slider, and then often misses the lever. With the latch, the arm joints are
the policy's own and only the gripper command is held at closed. That measures how much of lookc's missing SR the
reopening explains. It is a hand-made rule, not a method.

    tools/run_eval.py ... --latch-gripper
"""
from __future__ import annotations

import numpy as np
import torch

GRIPPER = 7          # action index of the gripper: +1 open, -1 closed (pd_joint_pos)


class GripperLatch:
    """Wraps a postprocessor; latched after the first closing command until reset()."""

    def __init__(self, post):
        self.post = post
        self.closed = False
        self.overrides = 0

    def reset(self) -> None:
        self.closed = False

    def __call__(self, action):
        action = self.post(action)
        a = action if isinstance(action, torch.Tensor) else np.asarray(action)
        g = a[..., GRIPPER]
        if self.closed:
            if bool((g > -1).any()):
                self.overrides += 1
            a = a.clone() if isinstance(a, torch.Tensor) else a.copy()
            a[..., GRIPPER] = -1.0
            return a
        if bool((g < 0).all()):
            self.closed = True
        return action


def enable_latch(policy, post) -> GripperLatch:
    """Returns the wrapped postprocessor; policy.reset() (called before every episode) also opens the latch."""
    latch = GripperLatch(post)
    reset = policy.reset

    def reset_both(*a, **kw):
        latch.reset()
        return reset(*a, **kw)

    policy.reset = reset_both
    return latch
