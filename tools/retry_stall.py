"""Evaluation-time retry on stall (plans/retry-on-stall.md): when the arm has been still for K control steps, back off
BACKOFF steps toward the episode's first joint configuration, empty the action queue and let the policy approach
again, at most MAX_RETRIES times per episode. eps, DELTA_SCALE and P95 were calibrated once on the t3_d control run
eval_runs/official-replan-50/2026-12-05_070444 (scenes 0-99) and are fixed.

    tools/run_eval.py ... --retry-on-stall
"""
from __future__ import annotations

import numpy as np

EPS = 5e-4           # rad: a step is still when max |dq| over the 7 arm joints is below this
K = 40               # consecutive still steps that trigger a back-off
BACKOFF = 20         # back-off steps
MAX_RETRIES = 2
DELTA_SCALE = 0.0393  # rad moved per unit of arm command (pd_joint_delta_pos, measured median)
P95 = np.array([0.1683, 0.343, 0.0989, 0.5703, 0.1614, 0.6767, 0.7359])  # per-joint |arm command| bound
GRIPPER = 7


class RetryOnStall:
    """Wraps pre (stall detection), policy.select_action (skipped during back-off) and post (back-off command)."""

    def __init__(self, policy, pre, post):
        self.policy, self.orig_pre, self.orig_post = policy, pre, post
        self.orig_reset, self.orig_select = policy.reset, policy.select_action
        self.clear()

    def clear(self) -> None:
        self.t, self.qpos0, self.prev, self.qpos, self.still = 0, None, None, None, 0
        self.backoff, self.retries, self.first_trigger, self.gripper = 0, 0, -1, None

    def reset(self, *a, **kw):
        self.clear()
        return self.orig_reset(*a, **kw)

    def pre(self, batch: dict):
        q = np.asarray(batch["observation.state"], dtype=np.float64).reshape(-1)[:7]
        self.qpos = q
        if self.qpos0 is None:
            self.qpos0 = q.copy()
        if self.backoff == 0:
            self.still = self.still + 1 if self.prev is not None and np.abs(q - self.prev).max() < EPS else 0
            self.prev = q
            if self.still >= K and self.retries < MAX_RETRIES:
                self.backoff, self.retries = BACKOFF, self.retries + 1
                if self.first_trigger < 0:
                    self.first_trigger = self.t
        self.t += 1
        return self.orig_pre(batch)

    def select_action(self, batch):
        if self.backoff > 0:
            return None  # the model is skipped; post() builds the back-off command
        return self.orig_select(batch)

    def post(self, action):
        if self.backoff == 0:
            action = self.orig_post(action)
            self.gripper = float(np.asarray(action, dtype=np.float32).reshape(-1)[GRIPPER])
            return action
        arm = np.clip((self.qpos0 - self.qpos) / DELTA_SCALE, -P95, P95)
        out = np.concatenate([arm, [self.gripper]]).astype(np.float32)[None]
        self.backoff -= 1
        if self.backoff == 0:  # empty the action queue; back-off steps do not count toward the next stall
            self.orig_reset()
            self.still, self.prev = 0, None
        return out


def enable_retry(policy, pre, post):
    """Returns (wrapper, pre, post); policy.reset() (called before every episode) clears the per-episode state."""
    w = RetryOnStall(policy, pre, post)
    policy.reset, policy.select_action = w.reset, w.select_action
    return w, w.pre, w.post
