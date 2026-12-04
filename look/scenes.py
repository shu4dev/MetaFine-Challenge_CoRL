#!/usr/bin/env python3
"""Frames at the LOOK pose, for dagger/probe.py.

For each held-out scene: reset, take the first base frame for the probe labels (which side each slider is on; the
base camera does not move), then let the demo planner bring the arm to the look pose of look/expert.py and close the
gripper. The base and wrist frames and the joint state there are what a policy sees when it decides which slider to
go to. Writes <out>/scenes.npz in the format dagger/probe.py extract caches its first frames in, so

    python look/scenes.py --seeds eval/seeds/dev/toggle_switch_table_100.json dagger/jobs/test_seeds_200.json \\
        --out look/work/probe [--look-cm 8]
    python dagger/probe.py extract b0=<dir>:none t3_look=<dir>:none ... --seeds <same files> --out look/work/probe
    python dagger/probe.py report look/work/probe

probes the decision at the look pose instead of at the first frame.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main() -> None:
    from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
    from mani_skill.utils import common

    from dagger.hints import scene_info
    from eval.eval_toggle_switch import _make_env, _variant_extra
    from look.expert import look_pose
    from utils.eval_common import build_base_env_kwargs, load_task_config

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--look-cm", type=float, default=8.0)
    args = p.parse_args()
    cache = args.out / "scenes.npz"
    if cache.exists():
        raise SystemExit(f"{cache} exists; delete it to render the look-pose frames again")

    seeds: list[int] = []
    for f in args.seeds:
        seeds += [int(s) for s in json.loads(f.read_text())["seeds"]]
    seeds = list(dict.fromkeys(seeds))
    cfg = load_task_config(REPO / "eval/configs/toggle_switch_table.yaml")
    kw = build_base_env_kwargs(cfg, extra=_variant_extra(cfg, "red"))
    kw["control_mode"] = "pd_joint_pos"      # the planner commands joint positions
    env = _make_env(kw)

    def frame(obs, cam):
        x = np.asarray(common.to_numpy(obs["sensor_data"][cam]["rgb"]), np.uint8)
        return x.reshape(x.shape[-3:])

    keep: dict[str, list] = {k: [] for k in ("seed", "base", "hand", "state", "red_px", "blue_px")}
    try:
        for s in seeds:
            obs, _ = env.reset(seed=s)
            base = env.unwrapped
            info = scene_info(frame(obs, "base_camera"), "red")
            if info is None:
                print(f"[look scenes] {s}: sliders not found in the first frame, skipped", flush=True)
                continue
            planner = PandaArmMotionPlanningSolver(env, vis=False, base_pose=base.agent.robot.pose,
                                                   visualize_target_grasp_pose=False, print_env_info=False)
            ok = planner.move_to_pose_with_RRTConnect(look_pose(base, args.look_cm)) != -1
            if ok:
                planner.close_gripper()
            planner.close()
            if not ok:
                print(f"[look scenes] {s}: look pose unreachable, skipped", flush=True)
                continue
            o = base.get_obs()
            keep["seed"].append(s)
            keep["base"].append(frame(o, "base_camera"))
            keep["hand"].append(frame(o, "hand_camera"))
            keep["state"].append(np.asarray(common.to_numpy(o["agent"]["qpos"]), np.float32).reshape(-1))
            keep["red_px"].append(info["target"])
            keep["blue_px"].append(info["other"])
    finally:
        env.close()
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{k: np.asarray(v) for k, v in keep.items()})
    print(f"[look scenes] {len(keep['seed'])}/{len(seeds)} scenes at the look pose ({args.look_cm} cm) -> {cache}")


if __name__ == "__main__":
    main()
