""""Look, then choose": the T3 demo planner with an information-gathering stage.

The demo planner (core/skill.py toggle_switch) knows the instructed slider from the simulator and heads straight
for it, so from the very first step the demonstrated motion depends on information the learner cannot see yet: in the
base camera the two sliders are ~9 px apart (4 px at pi0's 224 px input). This expert first moves to a LOOK pose above
the midpoint of both sliders, the same for either instruction, closes the gripper and holds still; from there the
wrist camera shows both colours clearly (look/README.md). Only then does it move to the instructed slider and do
what core/skill.py does: pre-grasp 4 cm back along the approach axis, grasp pose, 2.2 cm push, hold.

The pause lasts at least one action chunk (the evaluation replans every 25 steps), so a policy imitating it predicts
the target-dependent motion from a frame in which it can see the colours.

    toggle_switch_look(planner, part_name="button", look_cm=8.0, pause=30)
Same signature and return value as core/skill.py toggle_switch: -1 on failure, else the last env.step result.
dagger/relabel.py --expert look.expert:toggle_switch_look --expert-kwargs '{"look_cm": 8, "pause": 30}'
"""
from __future__ import annotations

import numpy as np

PRE_GRASP = 0.04     # m, core/skill.py toggle_switch pre_grasp_distance
LEVER = 0.022        # m, core/skill.py toggle_switch lever_distance
COLOURS = ("red", "blue")


def _vec(x, n: int) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)[:n]


def slider_poses(env) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Grasp pose (position, wxyz quaternion) of each colour's slider, as dagger/rollout.slider_points finds them."""
    from utils.grasp_compute import get_grasp_pose_from_config

    out = {}
    for c in COLOURS:
        gid = env._LINK_TO_JOINT_ID[env.scene_builder.switch_color[c]]
        pose = get_grasp_pose_from_config(env, "button", grasp_id=int(gid))
        out[c] = (_vec(pose.p, 3), _vec(pose.q, 4))
    return out


def look_pose(env, look_cm: float = 8.0):
    """Above the midpoint of the two sliders, look_cm back along the approach axis, gripper oriented as for grasping."""
    import sapien
    import transforms3d as t3d

    poses = slider_poses(env)
    (p_red, q_red), (p_blue, _) = poses["red"], poses["blue"]
    approach = t3d.quaternions.quat2mat(q_red)[:, 2]
    return sapien.Pose((p_red + p_blue) / 2 - approach * look_cm / 100, q_red)


def toggle_switch_look(planner, part_name: str = "button", look_cm: float = 8.0, pause: int = 30, verbose: bool = False):
    import sapien
    import transforms3d as t3d

    env = planner.env.unwrapped
    target = str(env.target_switch)
    p_t, q_t = slider_poses(env)[target]
    R = t3d.quaternions.quat2mat(q_t)
    approach, lever = R[:, 2], R[:, 0]

    # 1. the look pose: identical for both instructions
    if planner.move_to_pose_with_RRTConnect(look_pose(env, look_cm)) == -1:
        if verbose:
            print("look expert: look pose unreachable")
        return -1
    # 2. close the gripper (6 steps, as core/skill.py) and keep still: the learner looks here
    planner.close_gripper(t=6 + int(pause))
    # 3. to the instructed slider, then as core/skill.py toggle_switch
    pre = sapien.Pose(p_t - approach * PRE_GRASP, q_t)
    if planner.move_to_pose_with_screw(pre) == -1 and planner.move_to_pose_with_RRTConnect(pre) == -1:
        if verbose:
            print("look expert: pre-grasp unreachable")
        return -1
    planner.move_to_pose_with_screw(sapien.Pose(p_t, q_t))   # as core/skill.py: a partial approach may still push
    if planner.move_to_pose_with_screw(sapien.Pose(p_t + lever * LEVER, q_t)) == -1:
        if verbose:
            print("look expert: push failed")
        return -1
    hold = int(getattr(env, "toggle_hold_steps", 20)) + 10
    q = _vec(env.agent.robot.get_qpos(), 9)
    action = np.zeros(8, dtype=np.float32)
    action[:7] = q[:7]
    action[7] = -1.0     # pd_joint_pos: 7 arm joints + gripper, closed
    res = -1
    for _ in range(hold):
        res = planner.env.step(action)
    return res
