#!/usr/bin/env python3
"""Where the look demos start to depend on the instruction: the input of the masked contrastive loss (dagger/contrast.py).

A look demo (look/expert.py) is the same for both instructions up to the end of its pause at the look pose: the
approach, closing the gripper and holding still. Only then does it move to the instructed slider. For every episode
this finds that frame, the first one after the gripper closes in which the arm moves again (max |arm action| above
--thr; while it holds, the actions are ~1e-4). It writes DATASET/t3_diverge.json:

    {"episodes": [{"episode": i, "start": global index of frame 0, "length": n, "close": frame, "diverge": frame}],
     "diverge_index": [global index of each episode's diverge frame], ...}

dagger/contrast.py then compares the right and the swapped word only on target action steps at or after that
frame, i.e. on the part of each 50-step chunk whose demonstrated motion depends on the word.

    python look/contrast_mask.py look/work/look/dataset
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def diverge_frames(actions: np.ndarray, thr: float) -> tuple[int, int]:
    """(close, diverge) frames of one episode's (T, 8) actions; gripper < 0 = closed."""
    closed = np.flatnonzero(actions[:, 7] < 0)
    if not len(closed):
        raise ValueError("the gripper never closes")
    close = int(closed[0])
    # right after the close the arm still settles (up to ~1.3e-2), then holds at ~1e-4: the motion that depends on the
    # instruction starts at the first step above thr after the arm has settled
    # (the first, closing frame itself is exactly 0, so "settled" means a run of >= 10 still frames)
    still = np.abs(actions[close:, :7]).max(1) < 1e-3
    run = np.convolve(still, np.ones(10, dtype=int), "valid") == 10
    if not run.any():
        raise ValueError("the arm never holds still after the gripper closes")
    hold = int(np.flatnonzero(run)[0])
    moving = np.flatnonzero(np.abs(actions[close + hold:, :7]).max(1) > thr)
    if not len(moving):
        raise ValueError("the arm never moves after the gripper closes")
    return close, close + hold + int(moving[0])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", type=Path)
    p.add_argument("--thr", type=float, default=0.01, help="arm action magnitude that counts as moving")
    p.add_argument("--chunk", type=int, default=50, help="pi0 chunk size, for the reported masked share")
    a = p.parse_args()

    files = sorted((a.dataset / "data").glob("*/*.parquet"))
    df = pd.concat([pd.read_parquet(f, columns=["action", "episode_index", "frame_index", "index"]) for f in files])
    df = df.sort_values("index")
    eps, rows = [], []
    for ep, g in df.groupby("episode_index", sort=True):
        if not (np.diff(g["index"].values) == 1).all() or g["frame_index"].iloc[0] != 0:
            raise SystemExit(f"episode {ep}: frames are not contiguous")
        close, div = diverge_frames(np.stack(g["action"].values), a.thr)
        start, n = int(g["index"].iloc[0]), len(g)
        eps.append(dict(episode=int(ep), start=start, length=n, close=close, diverge=div))
        # share of (frame, chunk step) targets the contrast uses: frame t, step k with t + k >= diverge, t + k < n
        t = np.arange(n)[:, None] + np.arange(a.chunk)[None]
        rows.append(((t >= div) & (t < n)).sum() / (n * a.chunk))
    if [e["episode"] for e in eps] != list(range(len(eps))):
        raise SystemExit("episode indices are not 0..N-1")
    pause = np.array([e["diverge"] - e["close"] for e in eps])
    div = np.array([e["diverge"] for e in eps])
    lens = np.array([e["length"] for e in eps])
    stats = dict(episodes=len(eps), thr=a.thr, pause_steps=np.percentile(pause, [0, 50, 100]).tolist(),
                 diverge_frame=np.percentile(div, [0, 50, 100]).tolist(),
                 frames_from_diverge=float((lens - div).sum() / lens.sum()),
                 chunk_steps_used=float(np.average(rows, weights=lens)))
    out = a.dataset / "t3_diverge.json"
    out.write_text(json.dumps(dict(stats=stats, diverge_index=[e["start"] + e["diverge"] for e in eps],
                                   episodes=eps)) + "\n")
    print(f"[diverge] {out}: {json.dumps(stats)}")
    if pause.min() < 20:
        raise SystemExit(f"[diverge] some pauses are only {pause.min()} steps: not look demos, or --thr is off")


if __name__ == "__main__":
    main()
