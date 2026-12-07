"""Cross-fade at chunk switches: an execution-time change, no training.

pi0 replans every ``n = n_action_steps`` actions; the new chunk starts from scratch, and about a
third of the baseline's jerk sits at these switches (midterm). With blending, the first ``k`` arm
actions of each new chunk are mixed with the previous chunk's continuation, which the robot would
have executed next:

    a_i = (1 - alpha_i) * prev[n + i] + alpha_i * new[i],   alpha_i = (i + 1) / (k + 1),   i < k

The gripper command is never blended (it is binary). Blending is linear, so mixing pi0's normalised
actions equals mixing the raw joint deltas. ``policy.reset()`` (called at every episode start) drops
the previous chunk.

    python tools/run_eval.py ... --n-action-steps 25 --blend 5

Motion gate (``BLEND_GATE_EPS``, off by default). Smoothing next to a stop removed presses on T3
(final_study/README.md, "T3 C38H-A + motion-gated blending"). With the gate, a switch is blended only
if the previous chunk's continuation and the new chunk are both moving over the blended steps plus
``GATE_LOOKAHEAD`` more, and the gripper command keeps its sign there; otherwise the new chunk is
executed unchanged. "Moving" means max |raw arm action| > eps at every step, with raw actions
unnormalised by the model's action mean / std (``BLEND_STATS``: the model folder or its
``policy_postprocessor_step_0_unnormalizer_processor.safetensors``). ``BLEND_LOG`` (optional) gets
the counts of blended and skipped switches as JSON when the process exits.

    BLEND_GATE_EPS=0.01 BLEND_STATS=<model dir> BLEND_LOG=<file.json> python tools/run_eval.py ... --blend 5
"""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path

import torch

ARM = 7
GRIPPER = 7
GATE_LOOKAHEAD = 3
STATS_FILE = "policy_postprocessor_step_0_unnormalizer_processor.safetensors"


class MotionGate:
    """``(prev_slice, new_slice)`` normalised ``(B, L, D)`` -> ``(B,)`` True where both move and the gripper holds."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor, eps: float):
        self.mean, self.std, self.eps = mean.float(), std.float(), float(eps)
        self.counts = {"switches": 0, "blended": 0, "skipped_still": 0, "skipped_gripper": 0}

    @classmethod
    def from_stats(cls, path: str | os.PathLike, eps: float) -> "MotionGate":
        from safetensors.torch import load_file

        p = Path(path)
        d = load_file(str(p / STATS_FILE if p.is_dir() else p))
        return cls(d["action.mean"], d["action.std"], eps)

    def raw(self, x: torch.Tensor) -> torch.Tensor:
        d = self.mean.numel()  # the chunk may carry padded action dims past the dataset's
        return x[..., :d].float() * self.std.to(x.device) + self.mean.to(x.device)

    def __call__(self, prev: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        p, q = self.raw(prev), self.raw(new)
        moving = ((p[..., :ARM].abs().amax(-1) > self.eps).all(-1)
                  & (q[..., :ARM].abs().amax(-1) > self.eps).all(-1))
        g = torch.cat([p[..., GRIPPER], q[..., GRIPPER]], dim=1) > 0
        same_grip = g.all(-1) | (~g).all(-1)
        ok = moving & same_grip
        self.counts["switches"] += int(ok.numel())
        self.counts["blended"] += int(ok.sum())
        self.counts["skipped_still"] += int((~moving).sum())
        self.counts["skipped_gripper"] += int((moving & ~same_grip).sum())
        return ok


def blend_chunks(prev: torch.Tensor | None, new: torch.Tensor, n: int, k: int,
                 gate: MotionGate | None = None) -> torch.Tensor:
    """``prev``/``new`` (B, H, D) chunks; returns ``new`` with its first ``k`` arm actions cross-faded.
    With ``gate``, only the batch rows the gate passes are blended."""
    if prev is None or k <= 0:
        return new
    m = min(k, prev.shape[1] - n, new.shape[1])
    if m <= 0:
        return new
    alpha = torch.arange(1, m + 1, device=new.device, dtype=new.dtype) / (k + 1)
    mixed = (1 - alpha)[None, :, None] * prev[:, n:n + m, :ARM] + alpha[None, :, None] * new[:, :m, :ARM]
    out = new.clone()
    if gate is None:
        out[:, :m, :ARM] = mixed
        return out
    L = min(m + GATE_LOOKAHEAD, prev.shape[1] - n, new.shape[1])
    ok = gate(prev[:, n:n + L], new[:, :L])
    out[ok, :m, :ARM] = mixed[ok]
    return out


def gate_from_env() -> MotionGate | None:
    eps = os.environ.get("BLEND_GATE_EPS")
    if not eps:
        return None
    stats = os.environ.get("BLEND_STATS")
    if not stats:
        raise SystemExit("BLEND_GATE_EPS needs BLEND_STATS (the model folder with the action unnormaliser)")
    gate = MotionGate.from_stats(stats, float(eps))
    log = os.environ.get("BLEND_LOG")
    if log:
        atexit.register(lambda: Path(log).write_text(json.dumps(
            {**gate.counts, "eps": gate.eps, "lookahead": GATE_LOOKAHEAD, "stats": stats}, indent=1) + "\n"))
    return gate


def enable_blending(policy, k: int) -> None:
    """Patch a lerobot pi0 policy instance (``select_action`` calls ``predict_action_chunk``)."""
    predict, reset = policy.predict_action_chunk, policy.reset
    state: dict = {"prev": None}
    gate = gate_from_env()
    print(f"[blending] k={k}" + (f", motion gate eps={gate.eps} lookahead={GATE_LOOKAHEAD}" if gate else ""),
          flush=True)

    def blended_predict(batch, **kwargs):
        out = blend_chunks(state["prev"], predict(batch, **kwargs), int(policy.config.n_action_steps), k, gate)
        state["prev"] = out
        return out

    def blended_reset(*args, **kwargs):
        state["prev"] = None
        return reset(*args, **kwargs)

    policy.predict_action_chunk = blended_predict
    policy.reset = blended_reset
    policy._blend_k = k
    policy._blend_gate = gate
