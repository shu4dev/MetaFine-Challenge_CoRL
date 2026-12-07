#!/usr/bin/env python3
"""Concatenate LeRobot demo datasets into one training dataset, keeping the FIRST dataset's normalisation stats.

    python final_study/demos/merge_datasets.py outputs/demos/mix_smooth/lerobot \\
        demos/CoRL/toggle_switch_table/mixed/lerobot outputs/demos/smooth/lerobot

Used for the "mix" arm (original + smooth demos, final_study/README.md): lerobot-train takes the normalisation
stats from the training dataset whenever it starts from --policy.path, and lerobot's aggregate_datasets writes the
stats of the whole aggregate, so the first part's meta/stats.json (the original demos: B0's normalisation, as every
other arm) is copied over them (dagger/build_dataset.py aggregate --stats-from does the same). Builds into <out>.tmp
and renames it when the checks pass. Checks: episode and frame counts add up, every episode's global index is
contiguous (the hinge's stage table needs it), and the task strings are those of the parts.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def info(root: Path) -> dict:
    return json.loads((root / "meta/info.json").read_text())


def check(out: Path, parts: list[Path]) -> dict:
    from final_study.ctx_prior import load_demo_episodes

    want_eps = sum(info(p)["total_episodes"] for p in parts)
    want_frames = sum(info(p)["total_frames"] for p in parts)
    got = info(out)
    if (got["total_episodes"], got["total_frames"]) != (want_eps, want_frames):
        raise SystemExit(f"merged dataset has {got['total_episodes']} episodes / {got['total_frames']} frames, "
                         f"parts add up to {want_eps} / {want_frames}")
    eps = load_demo_episodes(out)  # raises if an episode's global index is not contiguous
    tasks = {e.instruction for e in eps}
    part_tasks = set().union(*({e.instruction for e in load_demo_episodes(p)} for p in parts))
    if tasks != part_tasks:
        raise SystemExit(f"task strings changed: {sorted(tasks ^ part_tasks)}")
    return {"episodes": want_eps, "frames": want_frames, "tasks": sorted(tasks)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("parts", type=Path, nargs="+", help="LeRobot roots; the first one's stats.json is kept")
    args = p.parse_args()
    out = args.out.resolve()
    parts = [q.resolve() for q in args.parts]
    if out.exists():
        print(f"[merge] {out} exists: nothing to do")
        return
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    from lerobot.datasets.aggregate import aggregate_datasets

    aggregate_datasets([q.name for q in parts], out.name, roots=parts, aggr_root=tmp)
    shutil.copy(parts[0] / "meta/stats.json", tmp / "meta/stats.json")
    summary = check(tmp, parts)
    (tmp / "merge_build.json").write_text(json.dumps(
        {"parts": [str(q) for q in parts], "stats_from": str(parts[0]), **summary}, indent=1) + "\n")
    tmp.rename(out)
    print(f"[merge] {out}: {summary['episodes']} episodes, {summary['frames']} frames, stats of {parts[0]}")


if __name__ == "__main__":
    main()
