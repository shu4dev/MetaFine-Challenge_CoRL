#!/usr/bin/env python3
"""T3 "look, then press" planner demos: stop above the switch, where the wrist camera sees both
colours, then go to the instructed slider and push it.

The look pose does not depend on the instruction: it is above the midpoint of the two sliders,
with the orientation of slider 0's grasp, ``--look-back`` metres back along the grasp approach
axis. Red and blue demos of a scene reach the same look pose (the path there is the planner's, and
its randomness does not depend on the colour), so the motion only reveals the target after the
stop, once the policy has seen both colours. Two styles:

    planner  stop-and-go like the original demos (RRTConnect to the look pose, stop, screw to the
             pre-grasp, close the gripper, screw in, push). For the RQ1 replication.
    smooth   rest-to-rest quintic spline to the look pose, stop, then one quintic spline through
             pre-grasp -> grasp -> push with the gripper closing on the way (as in
             gmm_test/smooth_demos/gen_smooth.py). For the combined final model.

The stop (``--look-steps``, default 30) is longer than the evaluation's replanning interval (25
actions), so a policy imitating it replans at least once from a frame where both colours are
visible. With 10 steps the measured stop was 8-11 steps: it could pass without any replan.

A demo is kept only if the instructed slider is toggled and the other one is not.

    python final_study/demos/gen_look.py gmm_test/smooth_demos/jobs200.txt out/src --style planner --procs 6

jobs file: one "seed colour" per line. Output: out/src/<colour>_<seed>/trajectory.h5 (+ .json), as
gen_smooth.py; then final_study/demos/build_dataset.sh replays, renders and converts them.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
PRE_GRASP, LEVER = 0.04, 0.022  # same constants as core/skill.py:toggle_switch


def look_poses(base, look_back: float):
    """(look_p, look_q, [pre-grasp, grasp, push] positions, target quaternion)."""
    import transforms3d as t3d

    from core.skill import get_grasp_pose_from_config

    grasps = [get_grasp_pose_from_config(base, "button", grasp_id=i) for i in (0, 1)]
    tid = int(base.target_switch_id)
    p1, q1 = np.array(grasps[tid].p), np.array(grasps[tid].q)
    R = t3d.quaternions.quat2mat(q1)
    q0 = np.array(grasps[0].q)  # colour-independent orientation for the look pose
    mid = (np.array(grasps[0].p) + np.array(grasps[1].p)) / 2
    look_p = mid - t3d.quaternions.quat2mat(q0)[:, 2] * look_back
    path = [p1 - R[:, 2] * PRE_GRASP, p1, p1 + R[:, 0] * LEVER]
    return look_p, q0, path, q1


def _hold(env, q7, grip, n):
    info = {}
    for _ in range(n):
        *_, info = env.step(np.hstack([q7, grip]).astype(np.float32))
    return info


def look_planner(planner, env, look_back: float, look_steps: int) -> dict:
    import sapien

    base = env.unwrapped
    look_p, look_q, path, q1 = look_poses(base, look_back)
    if planner.move_to_pose_with_RRTConnect(sapien.Pose(look_p, look_q)) == -1:
        return {}
    q = base.agent.robot.get_qpos().cpu().numpy()[0]
    _hold(env, q[:7], planner.OPEN, look_steps)
    pre = sapien.Pose(path[0], q1)
    if planner.move_to_pose_with_screw(pre) == -1 and planner.move_to_pose_with_RRTConnect(pre) == -1:
        return {}
    planner.close_gripper()
    planner.move_to_pose_with_screw(sapien.Pose(path[1], q1))  # as toggle_switch: continue on failure
    if planner.move_to_pose_with_screw(sapien.Pose(path[2], q1)) == -1:
        return {}
    q = base.agent.robot.get_qpos().cpu().numpy()[0]
    return _hold(env, q[:7], planner.CLOSED, int(getattr(base, "toggle_hold_steps", 20)) + 10)


def _quintic(knots, n_steps, dt):
    from scipy.interpolate import make_interp_spline

    t = np.concatenate([[0], np.cumsum(n_steps)]) * dt
    z = np.zeros(knots.shape[1])
    return make_interp_spline(t, knots, k=5, bc_type=([(1, z), (2, z)], [(1, z), (2, z)])), t


def look_smooth(planner, env, look_back: float, look_steps: int) -> dict:
    base = env.unwrapped
    look_p, look_q, path, q1 = look_poses(base, look_back)
    mp_, dt = planner.planner, base.control_timestep
    q = base.agent.robot.get_qpos().cpu().numpy()[0]

    # leg A: start -> look, rest to rest
    r = mp_.plan_qpos_to_pose(np.concatenate([look_p, look_q]), q, time_step=dt, wrt_world=True)
    if r["status"] != "Success":
        return {}
    knots_a = np.array([q[:7], r["position"][-1]])
    if len(r["position"]) < 3:
        return {}
    spline_a, t_a = _quintic(knots_a, [len(r["position"])], dt)
    for ti in np.arange(1, round(t_a[-1] / dt) + 1) * dt:
        env.step(np.hstack([spline_a(ti), planner.OPEN]))
    _hold(env, knots_a[-1], planner.OPEN, look_steps)

    # leg B: look -> pre-grasp -> grasp -> push, one spline, gripper closes at 60% of the first segment
    q = np.concatenate([knots_a[-1], base.agent.robot.get_qpos().cpu().numpy()[0][7:]])
    knots, n_steps = [knots_a[-1]], []
    for p in path:
        r = mp_.plan_screw(np.concatenate([p, q1]), q, time_step=dt)
        if r["status"] != "Success":
            return {}
        knots.append(r["position"][-1])
        n_steps.append(max(len(r["position"]), 2))
        q = np.concatenate([r["position"][-1], q[7:]])
    spline_b, t_b = _quintic(np.array(knots), n_steps, dt)
    close_at = 0.6 * t_b[1]
    for ti in np.arange(1, round(t_b[-1] / dt) + 1) * dt:
        env.step(np.hstack([spline_b(ti), planner.CLOSED if ti >= close_at else planner.OPEN]))
    return _hold(env, knots[-1], planner.CLOSED, int(getattr(base, "toggle_hold_steps", 20)) + 10)


def right_only(info: dict, colour: str) -> bool:
    def flag(k):
        v = info.get(k, False)
        return bool(v.reshape(-1)[0].item()) if hasattr(v, "reshape") else bool(v)
    other = "blue" if colour == "red" else "red"
    return flag("success") and flag(f"{colour}_toggled") and not flag(f"{other}_toggled")


def make_env(colour: str, obs_mode: str = "none"):
    import gymnasium as gym

    import core.env  # noqa: F401  registers envs
    return gym.make("toggle_switch_table", obs_mode=obs_mode, control_mode="pd_joint_pos", render_mode="rgb_array",
                    sensor_configs=dict(shader_pack="default", width=512, height=512, base_camera={"fov": 1.2217304763960306}),
                    human_render_camera_configs=dict(shader_pack="default"), viewer_camera_configs=dict(shader_pack="default"),
                    sim_backend="physx_cpu", object_name="100920", part_name="button", target_switch=colour)


def run(job):
    seed, colour, out, style, look_back, look_steps = job
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
    from mani_skill.utils.wrappers.record import RecordEpisode

    d = Path(out) / f"{colour}_{seed}"
    if (d / "trajectory.h5").exists():
        return seed, colour, "ok (exists)"
    d.mkdir(parents=True, exist_ok=True)
    env = RecordEpisode(make_env(colour), output_dir=str(d), trajectory_name="trajectory", save_video=False,
                        record_reward=False, video_fps=30, save_on_reset=False)
    status = "planner failed"
    try:
        env.reset(seed=seed)
        planner = PandaArmMotionPlanningSolver(env, vis=False, base_pose=env.unwrapped.agent.robot.pose,
                                               visualize_target_grasp_pose=False, print_env_info=False)
        info = (look_planner if style == "planner" else look_smooth)(planner, env, look_back, look_steps)
        if info:
            status = "ok" if right_only(info, colour) else "not right-only"
    except Exception as e:  # planner failures
        status = f"error {type(e).__name__}: {e}"
    ok = status == "ok"
    env.flush_trajectory(save=ok)
    env.close()
    if not ok:
        for f in d.iterdir():
            f.unlink()
        d.rmdir()
    return seed, colour, status


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jobs")
    p.add_argument("out")
    p.add_argument("--style", choices=["planner", "smooth"], required=True)
    # 0.08: both sliders fill the wrist view (checked by rendering 0.08 / 0.12 / 0.16 / 0.20 m)
    p.add_argument("--look-back", type=float, default=0.08, help="metres above the slider midpoint")
    p.add_argument("--look-steps", type=int, default=30,
                   help="control steps (20 Hz) to stay at the look pose; longer than the 25-step replanning "
                        "interval, so the policy replans at least once while it sees both colours")
    p.add_argument("--procs", type=int, default=6)
    a = p.parse_args()
    jobs = [(int(s), c, a.out, a.style, a.look_back, a.look_steps)
            for s, c in (line.split()[:2] for line in open(a.jobs) if line.strip())]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    mp.set_start_method("spawn")
    n_ok = 0
    with mp.Pool(a.procs, maxtasksperchild=1) as pool:
        for seed, colour, status in pool.imap_unordered(run, jobs):
            n_ok += status.startswith("ok")
            print(f"{colour} {seed} {status}", flush=True)
    print(f"done: {n_ok}/{len(jobs)} kept", flush=True)


if __name__ == "__main__":
    main()
