"""Load LeRobot-format demos (parquet only, no videos) and cut them into action chunks."""

from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

JOINT_DIMS = 7  # action = 7 joint deltas + 1 binary gripper command


@dataclass
class Episode:
    index: int
    instruction: str
    actions: np.ndarray  # (T, 8) float32
    timestamps: np.ndarray  # (T,)
    task_index: int = 0  # id used by the LeRobot dataset (tasks.parquet), same as ``batch["task_index"]``


def load_episodes(dataset_root: str | Path) -> list[Episode]:
    """``dataset_root`` is the ``.../lerobot`` directory of a LeRobot v3.0 dataset."""
    root = Path(dataset_root)
    files = sorted(glob.glob(str(root / "data" / "*" / "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet files under {root / 'data'}")
    df = pd.concat(
        [
            pq.read_table(f, columns=["action", "timestamp", "episode_index", "task", "task_index"]).to_pandas()
            for f in files
        ]
    ).reset_index(drop=True)
    episodes = []
    for idx, g in df.groupby("episode_index", sort=True):
        episodes.append(
            Episode(
                index=int(idx),
                instruction=str(g["task"].iloc[0]),
                actions=np.stack(g["action"].values).astype(np.float32),
                timestamps=g["timestamp"].to_numpy(np.float32),
                task_index=int(g["task_index"].iloc[0]),
            )
        )
    return episodes


def extract_chunks(ep: Episode, horizon: int = 50, stride: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Sliding windows over the joint dims of one episode.

    Returns ``chunks`` (N, horizon, 7) and ``progress`` (N,), the window centre as a
    fraction of the episode length. Episodes shorter than ``horizon`` yield nothing.
    """
    a = ep.actions[:, :JOINT_DIMS]
    t = len(a)
    starts = list(range(0, t - horizon + 1, stride))
    if not starts:
        return np.empty((0, horizon, JOINT_DIMS), np.float32), np.empty((0,), np.float32)
    chunks = np.stack([a[s : s + horizon] for s in starts])
    progress = np.array([(s + horizon / 2) / t for s in starts], np.float32)
    return chunks, progress
