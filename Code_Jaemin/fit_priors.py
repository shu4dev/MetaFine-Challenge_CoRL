"""Fit the motion priors on demos and check that they penalise roughness.

For every head (gaussian / hinge / gmm) and context mode (none / stage / stage_instr) a prior is
fitted on 80% of the episodes. On the held-out 20% each chunk is compared with

* a *rougher* copy: white noise of std ``k * (per-joint demo std)`` added to the raw actions;
* a *smoother* copy: 5-step moving average.

Reported per prior:

    clean       mean penalty on the held-out chunks
    rough@k     fraction of chunks whose penalty goes UP when noise is added (1.0 is ideal)
    smooth      fraction of chunks whose penalty does NOT go up when smoothed (hinge should be ~1.0)

The stage is the episode-progress bucket (a proxy, see prelim_study); the instruction is the
dataset's ``task_index``. Usage:

    python -m Code_Jaemin.fit_priors --task toggle_switch_table [--save]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from Code_Jaemin.demo_data import extract_chunks, load_episodes
from Code_Jaemin.motion_features import FeatureSpec, motion_features
from Code_Jaemin.priors import HEADS, ContextualPrior

REPO_ROOT = Path(__file__).resolve().parents[1]
NOISE_LEVELS = (0.1, 0.3)
N_STAGES = 3


def moving_average(a: torch.Tensor, window: int = 5) -> torch.Tensor:
    """``(B, H, D)`` smoothed along time with edge replication."""
    x = a.transpose(1, 2)
    x = F.pad(x, (window // 2, window // 2), mode="replicate")
    return F.avg_pool1d(x, window, stride=1).transpose(1, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--save", action="store_true", help="store the fitted priors under Code_Jaemin/results/priors/")
    args = ap.parse_args()

    episodes = load_episodes(REPO_ROOT / "demos" / "CoRL" / args.task / "mixed" / "lerobot")
    rng = np.random.default_rng(0)
    is_val = np.zeros(len(episodes), bool)
    is_val[rng.permutation(len(episodes))[: len(episodes) // 5]] = True

    chunks, ep_ids, progress = [], [], []
    for i, e in enumerate(episodes):
        c, p = extract_chunks(e, 50, 10)
        chunks.append(c)
        ep_ids += [i] * len(c)
        progress.append(p)
    chunks = torch.from_numpy(np.concatenate(chunks))
    ep_ids = np.array(ep_ids)
    stage = torch.from_numpy(np.minimum((np.concatenate(progress) * N_STAGES).astype(int), N_STAGES - 1))
    instr = torch.tensor([episodes[i].task_index for i in ep_ids])
    val = torch.from_numpy(is_val[ep_ids])
    spec = FeatureSpec()

    joint_std = chunks[~val].reshape(-1, chunks.shape[-1]).std(0)
    g = torch.Generator().manual_seed(0)
    feats = motion_features(chunks, spec)
    rough = {k: motion_features(chunks + k * joint_std * torch.randn(chunks.shape, generator=g), spec) for k in NOISE_LEVELS}
    smooth = motion_features(moving_average(chunks), spec)
    tr, va = ~val, val

    results, saved = [], []
    out_dir = REPO_ROOT / "Code_Jaemin" / "results" / "priors"
    for head in HEADS:
        for context in ("none", "stage", "stage_instr"):
            prior = ContextualPrior(head, context).fit(feats[tr], stage[tr], instr[tr])
            with torch.no_grad():
                pen = lambda f: prior.penalty(f[va], stage[va], instr[va])  # noqa: E731
                clean = pen(feats)
                row = {
                    "head": head,
                    "context": context,
                    "heads_fitted": len(prior.heads),
                    "clean": round(float(clean.mean()), 4),
                    **{f"rough@{k}": round(float((pen(rough[k]) > clean).float().mean()), 3) for k in NOISE_LEVELS},
                    "smooth": round(float((pen(smooth) <= clean + 1e-9).float().mean()), 3),
                }
            results.append(row)
            if args.save:
                out_dir.mkdir(parents=True, exist_ok=True)
                prior.save(out_dir / f"{args.task}_{head}_{context}.pt")
                saved.append(f"{args.task}_{head}_{context}.pt")

    out = {
        "task": args.task,
        "train_chunks": int(tr.sum()),
        "val_chunks": int(va.sum()),
        "noise_levels_x_joint_std": list(NOISE_LEVELS),
        "results": results,
        "saved": saved,
    }
    path = REPO_ROOT / "Code_Jaemin" / "results" / f"fit_priors_{args.task}.json"
    path.write_text(json.dumps(out, indent=2))

    print(f"{args.task}: train {out['train_chunks']} / val {out['val_chunks']} chunks")
    cols = ["head", "context", "heads_fitted", "clean", *[f"rough@{k}" for k in NOISE_LEVELS], "smooth"]
    print("  ".join(f"{c:>12}" for c in cols))
    for r in results:
        print("  ".join(f"{str(r[c]):>12}" for c in cols))
    print(f"saved {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
