#!/usr/bin/env python3
"""LeRobot datasets for DAgger, each with a scene table (dagger/hints.py) for the observation hints.

  orig-scenes  scene records of an existing dataset, from each episode's first base frame
      python dagger/build_dataset.py orig-scenes demos/CoRL/toggle_switch_table/mixed/lerobot \\
          dagger/work/mixed_scenes.json
  segments     relabelled branches (dagger/relabel.py) -> one LeRobot dataset + t3_scenes.json
      python dagger/build_dataset.py segments <branches dir> <out root>
  aggregate    concatenate datasets (original demos first) + their scene tables
      python dagger/build_dataset.py aggregate <out root> <root1>:<scenes1.json> <root2> ... \
          [--stats-from <root>]
               (a root without :scenes uses <root>/t3_scenes.json)

Segments are converted like gmm_test/paired/to_lerobot.py (frames = obs[:-1] + actions, h264
yuv444p crf 12, the official instruction as task) and given the original dataset's schema like
gmm_test/smooth_demos/fix_meta.py, so lerobot's aggregate_datasets accepts them. A segment's scene
record is the one of the rollout it branched from (its first frame shows the arm mid-motion).
Segments that end with the other slider toggled too are left out: they would teach pressing both,
and so are segments whose first frame is not the branch state (relabel.py start_qpos_err > --max-start-err).

--stats-from: lerobot-train replaces the checkpoint's normalisation stats with the training dataset's
meta/stats.json whenever it starts from --policy.path, and aggregate_datasets writes stats of the whole
aggregate. A DAgger arm would then fine-tune B0 under shifted state/action normalisation that no
control arm (b1/kp/crop train on the original demos) has. --stats-from <original root> copies that
dataset's stats.json, so every arm keeps B0's normalisation. Off by default: the round-1 d / dkp /
dcrop datasets were built without it (dagger/run.sh passes it for the fixed arms).
Both commands build into <out>.tmp and rename it when complete, so an interrupted build can be rerun.
segments --match-frames N keeps a seeded random subset of the usable segments whose frames first reach N
(the equal-budget behaviour-cloning control matches the expert frames of a DAgger arm).
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

ORIG = REPO / "demos/CoRL/toggle_switch_table/mixed/lerobot"
TASK = {"red": "Toggle the red switch on the table", "blue": "Toggle the blue switch on the table"}
RGB_H5 = "trajectory.rgb.pd_joint_delta_pos.physx_cpu.h5"


def colour_of_task(task: str) -> str:
    found = set(re.findall(r"\b(red|blue)\b", task.lower()))
    if len(found) != 1:
        raise ValueError(f"task {task!r} names {sorted(found) or 'no'} colour; expected exactly one of red / blue")
    return found.pop()


def orig_scenes(root: Path) -> list[dict | None]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from dagger.hints import scene_info
    from tools.target_mask import to_uint8

    ds = LeRobotDataset(root.name, root=root, video_backend="pyav")
    start = ds.meta.episodes["dataset_from_index"]
    infos = []
    for ep in range(ds.meta.total_episodes):
        x = ds[int(start[ep])]
        infos.append(scene_info(to_uint8(x["observation.images.base_camera"]), colour_of_task(x["task"])))
    return infos


def convert(dirs: list[Path], out: Path, repo_id: str) -> None:
    """gmm_test/paired/to_lerobot.py as a function."""
    import h5py

    import lerobot.datasets.lerobot_dataset as LD
    import lerobot.datasets.video_utils as VU
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    enc0 = VU.encode_video_frames

    def enc(imgs_dir, video_path, fps, vcodec="h264", pix_fmt="yuv444p", g=None, crf=12, **kw):
        return enc0(imgs_dir, video_path, fps, vcodec="h264", pix_fmt="yuv444p", g=None, crf=12, **kw)

    VU.encode_video_frames = LD.encode_video_frames = enc
    img = {"dtype": "video", "shape": (512, 512, 3), "names": ["height", "width", "channels"]}
    features = {
        "action": {"dtype": "float32", "shape": (8,), "names": [f"action_{i}" for i in range(8)]},
        "observation.state": {"dtype": "float32", "shape": (9,), "names": [f"joint_{i}" for i in range(9)]},
        "observation.images.base_camera": img, "observation.images.hand_camera": img,
    }
    ds = LeRobotDataset.create(repo_id=repo_id, fps=30, features=features, root=out, use_videos=True,
                               vcodec="h264", image_writer_threads=8)
    for i, d in enumerate(dirs):
        colour = d.name.split("_")[0]
        with h5py.File(d / RGB_H5) as f:
            t = f["traj_0"]
            A = t["actions"][:]
            Q = t["obs/agent/qpos"][:-1]
            B = t["obs/sensor_data/base_camera/rgb"][:-1]
            H = t["obs/sensor_data/hand_camera/rgb"][:-1]
        for k in range(len(A)):
            ds.add_frame({"action": A[k].astype(np.float32), "observation.state": Q[k].astype(np.float32),
                          "observation.images.base_camera": B[k], "observation.images.hand_camera": H[k],
                          "task": TASK[colour]})
        ds.save_episode()
        print(f"[segments {i + 1}/{len(dirs)}] {d.name} {len(A)} frames", flush=True)
    ds.finalize()


def fix_meta(root: Path, orig: Path = ORIG) -> None:
    """gmm_test/smooth_demos/fix_meta.py as a function; takes every feature definition from the original
    (aggregate_datasets requires identical ones; the videos are encoded the same way, h264 yuv444p)."""
    import pandas as pd

    o = json.loads((orig / "meta/info.json").read_text())
    od = pd.read_parquet(orig / "data/chunk-000/file-000.parquet")
    n = json.loads((root / "meta/info.json").read_text())
    for k, v in o["features"].items():
        if v["dtype"] == "video":
            info = n["features"][k].get("info") or {}
            assert not info or all(info.get(f) == v["info"][f] for f in ("video.codec", "video.pix_fmt")), \
                (k, info, v["info"])
    n["features"] = o["features"]
    n["robot_type"] = o["robot_type"]
    (root / "meta/info.json").write_text(json.dumps(n, indent=4))
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    inv = {v: k for k, v in tasks["task_index"].items()}
    for f in glob.glob(str(root / "data/*/*.parquet")):
        d = pd.read_parquet(f)
        d["task"] = d["task_index"].map(inv)
        assert d["task"].notna().all()
        d[list(od.columns)].to_parquet(f, index=False)


def staging(out: Path) -> Path:
    """<out>.tmp, emptied; refuses to touch a finished dataset (one with its t3_scenes.json)."""
    if (out / "t3_scenes.json").exists():
        raise SystemExit(f"{out} is already built; delete it to rebuild")
    if out.exists():  # left by an interrupted build from before staging existed
        shutil.rmtree(out)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    return tmp


def check(root: Path, scenes: list[dict | None], shown: Path | None = None) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    m = LeRobotDatasetMetadata(root.name, root=root)
    assert m.total_episodes == len(scenes), f"{root}: {m.total_episodes} episodes, {len(scenes)} scene records"
    for ep, (tasks, s) in enumerate(zip(m.episodes["tasks"], scenes)):
        assert s is None or s["colour"] == colour_of_task(tasks[0]), f"{root} episode {ep}: {tasks} vs {s}"
    print(f"[check] {shown or root}: {m.total_episodes} episodes, {m.total_frames} frames, "
          f"{sum(s is None for s in scenes)} without a scene record")


def main() -> None:
    from dagger.hints import save_table

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("orig-scenes")
    a.add_argument("root", type=Path)
    a.add_argument("out", type=Path)
    a = sub.add_parser("segments")
    a.add_argument("branches", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--max-start-err", type=float, default=1e-3,
                   help="drop segments whose first qpos differs from the branch state by more (rad / m)")
    a.add_argument("--match-frames", type=int, default=None,
                   help="keep a random subset of segments until their frames reach this many")
    a.add_argument("--seed", type=int, default=0, help="subset order for --match-frames")
    a = sub.add_parser("aggregate")
    a.add_argument("out", type=Path)
    a.add_argument("parts", nargs="+")
    a.add_argument("--stats-from", type=Path, default=None,
                   help="dataset root whose meta/stats.json the aggregate keeps (normally the original demos)")
    args = p.parse_args()

    if args.cmd == "orig-scenes":
        scenes = orig_scenes(args.root.resolve())
        args.out.parent.mkdir(parents=True, exist_ok=True)
        save_table(args.out, scenes)
        print(f"[orig-scenes] {len(scenes)} episodes, {sum(s is None for s in scenes)} not found -> {args.out}")

    elif args.cmd == "segments":
        import pickle

        rel = args.branches / "relabel"
        status = {d: json.loads((d / "status.json").read_text()) for d in rel.iterdir() if (d / "status.json").exists()}

        def off_start(s: dict) -> bool:  # missing for labels made before relabel.py measured it
            return s.get("start_qpos_err") is not None and s["start_qpos_err"] > args.max_start_err

        dirs = sorted(d for d, s in status.items() if s["replay_ok"] and not s["other_toggled"] and not off_start(s))
        errs = sorted(s["start_qpos_err"] for s in status.values() if s.get("start_qpos_err") is not None)
        print(f"[segments] {len(dirs)} of {len(status)} branches: "
              f"{sum(not s['replay_ok'] for s in status.values())} without a replayed expert segment, "
              f"{sum(s['replay_ok'] and bool(s['other_toggled']) for s in status.values())} ending with both toggled, "
              f"{sum(s['replay_ok'] and off_start(s) for s in status.values())} not starting at the branch state "
              f"(start error median {errs[len(errs) // 2] if errs else float('nan'):.1e}, "
              f"max {errs[-1] if errs else float('nan'):.1e}, {len(errs)} measured); "
              f"gripper kept closed in {sum(bool(s.get('kept_closed')) for s in status.values())}")
        if not dirs:
            raise SystemExit(f"no relabelled segments in {rel}")
        if args.match_frames:
            import numpy as np
            order = np.random.default_rng(args.seed).permutation(len(dirs))
            keep, total = [], 0
            for i in order:
                if total >= args.match_frames:
                    break
                keep.append(dirs[i])
                total += int(status[dirs[i]]["frames"])
            if total < args.match_frames:
                raise SystemExit(f"only {total} frames in {len(dirs)} usable segments, {args.match_frames} wanted")
            dirs = sorted(keep)
            print(f"[segments] --match-frames {args.match_frames}: kept {len(dirs)} segments, {total} frames")
        scenes = [pickle.loads((args.branches / "states" / f"{d.name}.pkl").read_bytes())["scene"] for d in dirs]
        out = args.out.resolve()
        tmp = staging(out)
        convert(dirs, tmp, out.name)
        fix_meta(tmp)
        save_table(tmp / "t3_scenes.json", scenes)
        (tmp / "t3_segments.json").write_text(json.dumps([d.name for d in dirs]) + "\n")
        check(tmp, scenes, out)
        tmp.rename(out)

    else:
        from lerobot.datasets.aggregate import aggregate_datasets

        roots, scenes = [], []
        for part in args.parts:
            root, _, table = part.partition(":")
            root = Path(root).resolve()
            roots.append(root)
            scenes += json.loads(Path(table or root / "t3_scenes.json").read_text())
        out = args.out.resolve()
        tmp = staging(out)
        aggregate_datasets([r.name for r in roots], out.name, roots=roots, aggr_root=tmp)
        if args.stats_from:
            shutil.copy(args.stats_from / "meta/stats.json", tmp / "meta/stats.json")
        (tmp / "t3_build.json").write_text(json.dumps(
            {"parts": [str(r) for r in roots],
             "stats_from": str(args.stats_from.resolve()) if args.stats_from else "aggregate"}, indent=1) + "\n")
        save_table(tmp / "t3_scenes.json", scenes)
        check(tmp, scenes, out)
        tmp.rename(out)
        print(f"[check] normalisation stats: {args.stats_from or 'aggregate of all parts'}")


if __name__ == "__main__":
    main()
