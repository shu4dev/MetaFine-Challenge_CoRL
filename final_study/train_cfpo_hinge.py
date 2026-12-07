#!/usr/bin/env python3
"""Dongheon's CFPO (look/pref_loss.py) and our stage-wise hinge prior (final_study/train_ctx_prior.py) in ONE
lerobot-train run: language decides where the arm goes (CFPO), the stage decides how it moves (hinge).
Same arguments as lerobot-train and the env vars of both modules:

    T3_PREF=<pairs.json> PREF_BRANCH=1 PREF_SUM=1 PREF_DOSE=1 PREF_DOSE_BC=1 ...   (CFPO, as cfpo/run.sh sets them)
    PRIOR_PATH=<hinge .npz> PRIOR_DATASET_ROOT=<the --dataset.root> PRIOR_LAMBDA=0.2   (hinge)
    python final_study/train_cfpo_hinge.py --policy.path=... --dataset.root=... [lerobot-train args]

PI0Policy.forward is wrapped three times, innermost first:

    hinge_bc   the hinge forward (flow loss + PRIOR_LAMBDA * hinge) on the BC batch of the step, lerobot's plain
               forward on any other batch (CFPO's aim pass in T3's D stage: its frames are not in the stage table)
    CFPO       look/pref_loss.forward: held reads and the branch / aim terms through policy.model.forward or the
               forward it saved at import (= hinge_bc), then the BC pass through hinge_bc
    mark_bc    remembers the batch lerobot passed in, so hinge_bc can tell the BC batch by identity

The hinge hook draws no random numbers and clears its stash before the BC pass, so the noise, time and pair draws
equal those of a CFPO run with the same seed: the two runs differ by the hinge term alone.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _arg(name: str) -> str | None:
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{name}=")), None)


def _check_env() -> None:
    if not os.environ.get("T3_PREF"):
        raise SystemExit("set T3_PREF (the CFPO pairs); for the hinge alone use final_study/train_ctx_prior.py")
    if os.environ.get("T3_CONTRAST") or os.environ.get("T3_HINT", "none") != "none":
        raise SystemExit("T3_CONTRAST / T3_HINT are not supported with the hinge")
    for k in ("PRIOR_PATH", "PRIOR_DATASET_ROOT"):
        if not os.environ.get(k):
            raise SystemExit(f"set {k}")
    root = _arg("dataset.root")
    if root and Path(os.environ["PRIOR_DATASET_ROOT"]).resolve() != Path(root).resolve():
        raise SystemExit("PRIOR_DATASET_ROOT must be the BC dataset (--dataset.root): the stage table is looked up "
                         "by the BC batch's frame index")


_check_env()

import final_study.train_ctx_prior as H  # noqa: E402  1. PI0Policy.forward = the hinge forward
from lerobot.policies.pi0 import modeling_pi0 as M  # noqa: E402

_bc = {"batch": None, "hinge_calls": 0, "plain_calls": 0}


def hinge_bc(self, batch, reduction="mean"):
    if batch is _bc["batch"]:
        _bc["hinge_calls"] += 1
        return H.forward(self, batch, reduction)
    _bc["plain_calls"] += 1
    return H._forward(self, batch, reduction)  # lerobot's own forward


M.PI0Policy.forward = hinge_bc
import look.pref_loss as C  # noqa: E402  2. CFPO saves hinge_bc as its inner forward and wraps it

if C._forward is not hinge_bc or M.PI0Policy.forward is not C.forward:
    raise RuntimeError("unexpected PI0Policy.forward chain: was look.pref_loss imported before this script?")


def mark_bc(self, batch, reduction="mean"):
    _bc["batch"] = batch
    try:
        return C.forward(self, batch, reduction)
    finally:
        _bc["batch"] = None


M.PI0Policy.forward = mark_bc  # 3.
print(f"[train_cfpo_hinge] CFPO pairs {os.environ['T3_PREF']} + hinge {os.environ['PRIOR_PATH']} "
      f"lambda={H.LAMBDA} t_max={H.T_MAX} on {os.environ['PRIOR_DATASET_ROOT']}", flush=True)

if __name__ == "__main__":
    from lerobot.scripts.lerobot_train import main

    main()
    out = _arg("output_dir")
    if out:  # provenance, beside dagger/train.py's t3_hint.json
        Path(out, "cfpo_hinge.json").write_text(json.dumps(
            {"pref_pairs": os.environ.get("T3_PREF"),
             "pref_flags": {k: v for k, v in os.environ.items() if k.startswith("PREF_")},
             "prior_path": os.environ.get("PRIOR_PATH"), "prior_lambda": H.LAMBDA, "prior_tmax": H.T_MAX,
             "prior_dataset_root": os.environ.get("PRIOR_DATASET_ROOT"),
             "forward_calls": {"hinge": _bc["hinge_calls"], "plain": _bc["plain_calls"]}}, indent=2) + "\n")
