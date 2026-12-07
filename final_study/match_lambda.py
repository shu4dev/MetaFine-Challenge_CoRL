#!/usr/bin/env python3
"""Give a new prior arm the pull of an existing one: lambda_new = lambda_ref * rise_ref / rise_new.

"Rise" is how much the mean prior penalty (-log_prob) over every window of the demos grows when the
arm actions are perturbed by ``--noise`` x the per-joint action std (white noise per step; the rule
README "Lambdas" used for the T3 hinge: 0.05 x std). Stages and colours come from the clean demos,
each prior scores windows of its own length, and both see the same noisy actions. Only the demos are
used, no policy rollout, so the choice is fixed before any run of the new arm.

    python final_study/match_lambda.py --dataset-root demos/CoRL/put_blocks_into_boxes/mixed/lerobot \\
        --ref final_study/priors/t4_orig_hinge_stage.npz --ref-lambda 0.2 \\
        --new final_study/priors/t4_orig_hinge_spec_stage.npz

Writes ``<new>.lambda.json`` beside the new prior.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from final_study.ctx_prior import (ARM, ConditionalMotionPrior, color_of, load_demo_episodes,  # noqa: E402
                                   windows)
from final_study.stages import step_stages  # noqa: E402


def mean_penalty(prior: ConditionalMotionPrior, episodes, arm_actions: list[np.ndarray]) -> float:
    """Mean -log_prob over every window of every episode (``arm_actions[i]`` replaces episode i's arm)."""
    L = prior.win_len
    total, count = 0.0, 0
    with torch.no_grad():
        for ep, arm in zip(episodes, arm_actions):
            win = windows(arm, 1, L)
            if not len(win):
                continue
            stage = step_stages(ep.actions)[np.arange(len(win)) + L // 2]
            color = np.full(len(win), color_of(ep.instruction))
            pen = -prior.log_prob(torch.as_tensor(win, dtype=torch.float64), stage, color).double()
            total += float(pen.sum())
            count += len(win)
    return total / count


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", required=True)
    p.add_argument("--ref", required=True, help="prior .npz of the existing arm")
    p.add_argument("--ref-lambda", type=float, required=True)
    p.add_argument("--new", required=True, help="prior .npz of the new arm")
    p.add_argument("--noise", type=float, default=0.05, help="noise std as a share of the per-joint action std")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()

    episodes = load_demo_episodes(args.dataset_root)
    clean = [ep.actions[:, :ARM] for ep in episodes]
    std = np.concatenate(clean).std(0)
    rng = np.random.default_rng(args.seed)
    noisy = [a + args.noise * std * rng.normal(size=a.shape) for a in clean]

    out = {"dataset_root": args.dataset_root, "noise_x_std": args.noise, "seed": args.seed,
           "ref": args.ref, "ref_lambda": args.ref_lambda, "new": args.new}
    rise = {}
    for tag, path in (("ref", args.ref), ("new", args.new)):
        prior = ConditionalMotionPrior.load(path)
        c, n = mean_penalty(prior, episodes, clean), mean_penalty(prior, episodes, noisy)
        rise[tag] = n - c
        out[tag + "_penalty"] = {"clean": round(c, 5), "noisy": round(n, 5), "rise": round(n - c, 5),
                                 "win_len": prior.win_len}
        print(f"[{tag}] {Path(path).name}: penalty {c:.4f} -> {n:.4f} (rise {n - c:.4f}), windows of {prior.win_len}")
    if rise["new"] <= 0:
        raise SystemExit("the new prior does not rise under noise: no matching lambda")
    lam = args.ref_lambda * rise["ref"] / rise["new"]
    out["lambda_new"] = lam
    out["lambda_new_rounded"] = float(f"{lam:.2g}")
    print(f"lambda_new = {args.ref_lambda} x {rise['ref']:.4f} / {rise['new']:.4f} = {lam:.4g} "
          f"(use {out['lambda_new_rounded']:g})")
    dest = Path(args.new).with_suffix(".lambda.json")
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
