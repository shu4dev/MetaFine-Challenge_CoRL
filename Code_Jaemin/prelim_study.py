"""Preliminary study: do motion features differ across instructions and episode progress?

Usage:
    python -m Code_Jaemin.prelim_study --task toggle_switch_table
    python -m Code_Jaemin.prelim_study --task grasp_move_mug

Only demo parquet files are read; no GPU, simulator or videos. Output goes to
``Code_Jaemin/results/prelim_<task>.json``.

Overlapping chunks from one episode are strongly correlated, so the instruction effect is
tested with an *episode-level* permutation (instruction labels are shuffled across episodes),
not a per-chunk test. Progress buckets are an episode-position proxy for stages; real stage
labels come from the simulator replay (#18, #20).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from Code_Jaemin.demo_data import extract_chunks, load_episodes
from Code_Jaemin.motion_features import FeatureSpec, motion_features

REPO_ROOT = Path(__file__).resolve().parents[1]
N_PERM = 2000


def eta_squared(x: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Per-feature fraction of variance explained by ``groups`` (x: (N, F), groups: (N,) ints)."""
    grand = x.mean(0)
    ss_total = ((x - grand) ** 2).sum(0)
    ss_between = np.zeros(x.shape[1])
    for g in np.unique(groups):
        xg = x[groups == g]
        ss_between += len(xg) * (xg.mean(0) - grand) ** 2
    return ss_between / np.maximum(ss_total, 1e-12)


def instruction_permutation_test(feats, ep_ids, ep_instr_idx, rng) -> tuple[np.ndarray, np.ndarray]:
    """eta^2 of instruction and its episode-level permutation p-value, per feature."""
    chunk_group = ep_instr_idx[ep_ids]
    observed = eta_squared(feats, chunk_group)
    exceed = np.zeros_like(observed)
    for _ in range(N_PERM):
        perm = rng.permutation(ep_instr_idx)
        exceed += eta_squared(feats, perm[ep_ids]) >= observed
    return observed, (exceed + 1) / (N_PERM + 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--buckets", type=int, default=3)
    args = ap.parse_args()

    root = REPO_ROOT / "demos" / "CoRL" / args.task / "mixed" / "lerobot"
    episodes = load_episodes(root)
    # Timestamps are labelled at 30 fps but control runs at 20 Hz (docs/SETUP.md); use the physical rate.
    spec = FeatureSpec()
    fps = spec.fps
    lengths = np.array([len(e.actions) for e in episodes])

    instructions = sorted({e.instruction for e in episodes})
    instr_idx = np.array([instructions.index(e.instruction) for e in episodes])

    chunks, ep_ids, progress = [], [], []
    for i, e in enumerate(episodes):
        c, p = extract_chunks(e, args.horizon, args.stride)
        chunks.append(c)
        ep_ids += [i] * len(c)
        progress.append(p)
    chunks, progress, ep_ids = np.concatenate(chunks), np.concatenate(progress), np.array(ep_ids)
    feats = motion_features(torch.from_numpy(chunks), spec).numpy()
    bucket = np.minimum((progress * args.buckets).astype(int), args.buckets - 1)
    names = spec.names()

    rng = np.random.default_rng(0)
    eta_instr, p_instr = instruction_permutation_test(feats, ep_ids, instr_idx, rng)
    eta_bucket = eta_squared(feats, bucket)

    out = {
        "task": args.task,
        "episodes": len(episodes),
        "chunks": int(len(chunks)),
        "episodes_shorter_than_horizon": int((lengths < args.horizon).sum()),
        "episode_length": {"min": int(lengths.min()), "median": float(np.median(lengths)), "max": int(lengths.max())},
        "fps_used": fps,
        "horizon": args.horizon,
        "stride": args.stride,
        "features": names,
        "instructions": instructions,
        "per_instruction_mean": {ins: feats[instr_idx[ep_ids] == k].mean(0).round(3).tolist() for k, ins in enumerate(instructions)},
        "per_bucket_mean": {str(b): feats[bucket == b].mean(0).round(3).tolist() for b in range(args.buckets)},
        "eta2_instruction": eta_instr.round(4).tolist(),
        "p_instruction_episode_permutation": p_instr.round(4).tolist(),
        "eta2_progress_bucket": eta_bucket.round(4).tolist(),
        "n_perm": N_PERM,
    }
    out_path = REPO_ROOT / "Code_Jaemin" / "results" / f"prelim_{args.task}.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))

    print(f"{args.task}: {len(episodes)} episodes, {len(chunks)} chunks, length {out['episode_length']}, fps≈{fps:.1f}")
    print(f"{'feature':<16}{'eta2 instr':>12}{'p(episode perm)':>18}{'eta2 progress':>16}")
    for n, ei, pi, eb in zip(names, eta_instr, p_instr, eta_bucket):
        print(f"{n:<16}{ei:>12.4f}{pi:>18.4f}{eb:>16.4f}")
    print(f"saved {out_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
