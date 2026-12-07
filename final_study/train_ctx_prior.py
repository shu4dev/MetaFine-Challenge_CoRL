#!/usr/bin/env python3
"""lerobot-train with the context-conditioned motion-prior loss (same arguments as lerobot-train).

    PRIOR_PATH=final_study/priors/t3_orig_stage_instr.npz \\
    PRIOR_DATASET_ROOT=demos/CoRL/toggle_switch_table/mixed/lerobot \\
    PRIOR_LAMBDA=1e-2 \\
    python final_study/train_ctx_prior.py --policy.path=... --dataset.root=<same root> [lerobot-train args]

loss = flow-matching loss + PRIOR_LAMBDA * aux (see final_study/prior_loss.py). Each window's
stage comes from the demo it was cut from (``StageTable`` over LeRobot's global ``index``), the
colour from the instruction tokens. aux is computed and logged even when PRIOR_LAMBDA=0, so the
control run logs it too. The hooks are the ones gmm_test/train_prior.py used at the midterm.

Env vars: PRIOR_PATH, PRIOR_DATASET_ROOT (must be the --dataset.root you train on),
PRIOR_LAMBDA (default 0), PRIOR_TMAX (default 1: every noise level; e.g. 0.3 applies the prior only
to samples with noise level t < 0.3, see prior_aux), ACTION_STATS (default <PRIOR_DATASET_ROOT>/meta/stats.json),
PRIOR_LOG (optional csv: step, flow loss, aux, per-stage NLL).
PRIOR_STAGE_RULE: gripper (default, final_study.stages.step_stages) or look_pause (stage 3 = the T3 look
pause, scored by the prior's head for stage 3, which must be switched off; C38H-A2).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import torch  # noqa: E402

from final_study.ctx_prior import ConditionalMotionPrior, StageTable, load_demo_episodes  # noqa: E402
from final_study.stages import PAUSE_STAGE, STAGE_RULES  # noqa: E402
from final_study.prior_loss import (colour_from_tokens, denoised_chunk, prior_aux,  # noqa: E402
                                    window_valid)

from lerobot.policies.pi0 import modeling_pi0 as M  # noqa: E402
from lerobot.utils.constants import OBS_LANGUAGE_TOKENS  # noqa: E402

DATASET_ROOT = Path(os.environ["PRIOR_DATASET_ROOT"])
LAMBDA = float(os.environ.get("PRIOR_LAMBDA", "0"))
T_MAX = float(os.environ.get("PRIOR_TMAX", "1"))
PRIOR = ConditionalMotionPrior.load(os.environ["PRIOR_PATH"])
STAGE_RULE = os.environ.get("PRIOR_STAGE_RULE", "gripper")  # look_pause: C38H-A2, no hinge on the T3 look pause
if STAGE_RULE not in STAGE_RULES:
    raise SystemExit(f"PRIOR_STAGE_RULE must be one of {sorted(STAGE_RULES)}, got {STAGE_RULE!r}")
TABLE = StageTable(load_demo_episodes(DATASET_ROOT), STAGE_RULES[STAGE_RULE])
if STAGE_RULE == "look_pause":  # the pause stage has no head of its own: it must fall back to a switched-off head
    _off = PRIOR.priors[PRIOR.key(PAUSE_STAGE, -1)]
    if float(_off.thr.min()) < 1e5:
        raise SystemExit(f"PRIOR_STAGE_RULE=look_pause needs the pause stage's head ({PRIOR.key(PAUSE_STAGE, -1)!r}) "
                         "switched off (final_study/stage_only_prior.py)")
    print(f"[train_ctx_prior] stage rule look_pause: {int((TABLE.stage == PAUSE_STAGE).sum())} pause frames of "
          f"{int((TABLE.stage >= 0).sum())}, head {PRIOR.key(PAUSE_STAGE, -1)!r} off", flush=True)
_stats = json.load(open(os.environ.get("ACTION_STATS", DATASET_ROOT / "meta" / "stats.json")))["action"]
MEAN, STD = torch.tensor(_stats["mean"][:7]), torch.tensor(_stats["std"][:7])
LOG = os.environ.get("PRIOR_LOG")
print(f"[train_ctx_prior] prior {os.environ['PRIOR_PATH']} context={PRIOR.context} heads={list(PRIOR.priors)} "
      f"lambda={LAMBDA} t_max={T_MAX}", flush=True)

_stash: dict = {}
_step = [0]
_sample_noise, _sample_time, _apply_checkpoint = (
    M.PI0Pytorch.sample_noise, M.PI0Pytorch.sample_time, M.PI0Pytorch._apply_checkpoint)


def sample_noise(self, shape, device):
    _stash["noise"] = _sample_noise(self, shape, device)
    return _stash["noise"]


def sample_time(self, bsize, device):
    _stash["time"] = _sample_time(self, bsize, device)
    return _stash["time"]


def apply_checkpoint(self, func, *args, **kwargs):
    out = _apply_checkpoint(self, func, *args, **kwargs)
    if getattr(func, "__name__", "") == "action_out_proj_func":
        _stash["v"] = out
    return out


M.PI0Pytorch.sample_noise = sample_noise
M.PI0Pytorch.sample_time = sample_time
M.PI0Pytorch._apply_checkpoint = apply_checkpoint
_forward = M.PI0Policy.forward


def forward(self, batch, reduction="mean"):
    _stash.clear()
    loss, out = _forward(self, batch, reduction)
    if not self.training or "v" not in _stash:
        return loss, out
    if "index" not in batch:
        raise KeyError("batch has no 'index'; the stage lookup needs LeRobot's global frame index")
    v = _stash["v"].float()
    time = _stash["time"].float()
    actions = M.pad_vector(batch[M.ACTION], self.config.max_action_dim).float()
    a_hat = denoised_chunk(_stash["noise"].float(), time, v, actions, MEAN, STD)
    L = PRIOR.win_len  # W, or SPEC_W for the hinge_spec head
    b, n = a_hat.shape[0], a_hat.shape[1] - L + 1
    stage = TABLE.window_stages(batch["index"], n, L).to(v.device)
    colour = colour_from_tokens(batch[OBS_LANGUAGE_TOKENS]).to(v.device)
    valid = window_valid(batch.get("action_is_pad"), b, n, v.device, L)
    PRIOR.to(v.device)
    aux, info = prior_aux(PRIOR, a_hat, time, stage, colour, valid, t_max=T_MAX)
    if LAMBDA > 0:
        loss = loss + LAMBDA * aux
    out["prior_nll"] = aux.item()
    out.update(info)
    _step[0] += 1
    if LOG:
        per_stage = ",".join(f"{info.get(f'prior_nll_s{s}', float('nan')):.4f}" for s in range(3))
        with open(LOG, "a") as f:
            f.write(f"{_step[0]},{out['loss']:.6f},{aux.item():.4f},{per_stage},{info['prior_valid_frac']:.3f},"
                    f"{info['prior_active_frac']:.2f}\n")
    return loss, out


M.PI0Policy.forward = forward

if __name__ == "__main__":
    from lerobot.scripts.lerobot_train import main

    main()
