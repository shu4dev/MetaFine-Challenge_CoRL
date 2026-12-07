"""T4 grasp-correction demos (the T4 "D" data, the counterpart of cfpo/t3_aim.py): the arm is moved off the grasp pose
of the instructed cube, as the T4 policies miss it, and the planner records the grasp from there.

    PYTHONPATH=. python cfpo/t4_grasp.py states  [--limit N]      # $T4_AIM/{ctl,rej}/branches.jsonl + states/*.pkl
    PYTHONPATH=. python cfpo/t4_grasp.py relabel ctl|rej [--procs 12] [--limit N]
    PYTHONPATH=. python cfpo/t4_grasp.py build ctl|rej             # $T4_AIM/dataset_ctl, dataset_rej (LeRobot)
    PYTHONPATH=. python cfpo/t4_grasp.py pairs                     # $T4_AIM/pairs.json (aim_train / aim_held)

$T4_AIM defaults to outputs/cfpo/t4/data/aim. T4_RENDER_BACKEND=cpu renders on the CPU (with CUDA_VISIBLE_DEVICES=
the run touches no GPU). Why these states (final_study/README.md, "T4 failure diagnosis"; B0 and P,
dev): when the left box stays empty, the gripper went to the instructed cube but closed too high (the TCP more than
2 cm above the cube centre: 77-80% of missed closes) or 2-3 cm off-centre (the cube slips when lifted).

States: two per organizer source demo (demos/CoRL/put_blocks_into_boxes/<colour>/put_blocks_<colour>.h5, 100 per
colour), both from frame g, the first frame whose gripper command closes: the arm is at the planner's grasp pose of the
instructed cube with the gripper open. The TCP is moved by inverse kinematics (orientation kept, cfpo/t3_aim.py
Snapper), gripper still open:
  high  up by dz in {25, 30, 35} mm (the fingertips clear the cube top);
  side  along the TCP x axis (horizontal, across the closing direction, so the open fingers stay outside the cube
        faces) by s in {-35, -30, -25, 25, 30, 35} mm. (Smoke, 2026-12-05: at 20-30 mm closing in place still
        grasped 4 of 6, as the diagnosis found: 90-95% at 2-3 cm, 19-25% at 3-4 cm.)
dz and s are drawn per demo from a generator keyed by the seed. A state is dropped if the IK misses by > 1 mm or the
cube moves > 3 mm while the arm holds the moved pose for 3 steps (contact).

Both arms then run the first stage of core/skill.py put_blocks_into_boxes (close, lift 15 cm, over the left box, down,
open, up), from a different grasp pose:
  chosen (ctl)  = move straight (screw) to the planner's grasp pose, then the stage;
  rejected (rej) = the stage from where the arm is (what the policies do: close at once).
A state is kept when chosen puts the instructed cube in the left box, rejected does not, and both RGB replays have >= H
frames. D trains BC on the chosen chunks only (PREF_AIM_BC=1); look/pref_loss.py also reads the rejected dataset for
its held-out read (by the sign of the 5th field: + high, - side). 20 % of the demo seeds are held out (t3_aim.py
held_seeds). Only the first KEEP planner steps are replayed with RGB (cfpo/t4_pairs.py run, which this reuses).
The simulator state is used for labels only, never as policy input.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import cfpo.t4_pairs as T4  # noqa: E402

W = Path(os.environ.get("T4_AIM") or REPO / "outputs/cfpo/t4/data/aim").resolve()
COLOURS = T4.COLOURS
DZ_MM = (25, 30, 35)
SIDE_MM = (-35, -30, -25, 25, 30, 35)
FINGER_LENGTH = 0.025        # core/skill.py put_blocks_into_boxes
MAX_IK_MM = 1.0
MAX_CUBE_MOVE_MM = 3.0
RENDER = os.environ.get("T4_RENDER_BACKEND", "gpu")   # "cpu": no GPU at all (trossen, 2026-12-05: matches the GPU
                                                      # frames of the T4 cf dataset to 1/255 mean, video noise)


def _make_env(colour: str, record_dir: Path | None = None):
    import gymnasium as gym
    import core.env  # noqa: F401
    env = gym.make("put_blocks_into_boxes", obs_mode="none", control_mode="pd_joint_pos", render_mode="rgb_array",
                   sensor_configs=dict(shader_pack="default", width=512, height=512, base_camera={"fov": 1.0}),
                   human_render_camera_configs=dict(shader_pack="default"),
                   viewer_camera_configs=dict(shader_pack="default"),
                   sim_backend="physx_cpu", render_backend=RENDER, special_cube=colour)
    if record_dir is not None:   # the replay (utils/replay_trajectory.py) reuses these env kwargs, render_backend too
        from mani_skill.utils.wrappers.record import RecordEpisode
        env = RecordEpisode(env, output_dir=str(record_dir), trajectory_name="trajectory", save_video=False,
                            record_reward=False, video_fps=30, save_on_reset=False)
    return env


def _vec(x, n):
    from dagger.diagnose import _vec as v
    return v(x, n)


def tcp_x_axis(base) -> np.ndarray:
    """The TCP x axis projected on the table (across the fingers' closing direction for a top-down grasp)."""
    m = base.agent.tcp.pose.to_transformation_matrix()[0].cpu().numpy()
    x = np.array([m[0, 0], m[1, 0], 0.0])
    return x / np.linalg.norm(x)


def grasp_pose(base):
    """The planner's grasp pose for the instructed cube (core/skill.py put_blocks_into_boxes, first stage)."""
    from mani_skill.examples.motionplanning.base_motionplanner.utils import compute_grasp_info_by_obb, get_actor_obb
    approaching = np.array([0, 0, -1])
    closing = base.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    info = compute_grasp_info_by_obb(get_actor_obb(base._get_special_cube()), approaching=approaching,
                                     target_closing=closing, depth=FINGER_LENGTH)
    return base.agent.build_grasp_pose(approaching, info["closing"], info["center"])


# ---------------------------------------------------------------- states
def draws(seed: int) -> tuple[int, int]:
    g = np.random.default_rng([4, int(seed)])
    return int(g.choice(DZ_MM)), int(g.choice(SIDE_MM))


def states(limit: int | None) -> None:
    import h5py
    from cfpo.t3_aim import Snapper
    rows = {"ctl": [], "rej": []}
    for arm in rows:
        (W / arm / "states").mkdir(parents=True, exist_ok=True)
    count = {"demos": 0, "ik": 0, "contact": 0, "kept": 0}
    for colour in COLOURS:
        src = T4.G / colour / f"put_blocks_{colour}"
        episodes = json.loads(src.with_suffix(".json").read_text())["episodes"][:limit]
        env = _make_env(colour)
        base = env.unwrapped
        snap = None
        try:
            with h5py.File(src.with_suffix(".h5")) as f:
                for e in episodes:
                    count["demos"] += 1
                    seed, tr = int(e["episode_seed"]), f[f"traj_{e['episode_id']}"]
                    acts = tr["actions"][:]
                    g = int(np.argmax(acts[:, 7] < 0))
                    state = T4._index(tr["env_states"], g)
                    dz, s = draws(seed)
                    for kind, mm in (("high", dz), ("side", s)):
                        env.reset(seed=seed)
                        base.set_state_dict(state)
                        snap = snap or Snapper(base)
                        cube = base._get_special_cube()
                        c0 = _vec(cube.pose.p, 3)
                        tcp0 = _vec(base.agent.tcp.pose.p, 3)
                        delta = np.array([0, 0, mm / 1000]) if kind == "high" else tcp_x_axis(base) * mm / 1000
                        ok, e_mm, _ = snap.move(base, delta)
                        name = f"{colour}_{seed}_{kind[0]}{g:03d}"
                        if not ok or e_mm > MAX_IK_MM:
                            count["ik"] += 1
                            print(f"[t4 grasp] {name}: IK failed ({e_mm:.2f} mm)", flush=True)
                            continue
                        moved = base.get_state_dict()
                        q1 = np.asarray(base.agent.robot.get_qpos().cpu()).reshape(-1)
                        hold = np.concatenate([q1[:7], acts[g - 1, 7:8]]).astype(np.float32)
                        for _ in range(3):
                            env.step(hold)
                        moved_mm = float(np.linalg.norm(_vec(cube.pose.p, 3) - c0) * 1000)
                        if moved_mm > MAX_CUBE_MOVE_MM:
                            count["contact"] += 1
                            print(f"[t4 grasp] {name}: cube moved {moved_mm:.1f} mm (contact)", flush=True)
                            continue
                        count["kept"] += 1
                        row = {"name": name, "seed": seed, "colour": colour, "t": g, "kind": kind,
                               "offset_mm": mm, "episode_id": int(e["episode_id"]),
                               "tcp_grasp": tcp0.tolist(), "cube": c0.tolist()}
                        for arm in rows:
                            (W / arm / "states" / f"{name}.pkl").write_bytes(
                                pickle.dumps({"state": moved, "qpos": q1}, protocol=pickle.HIGHEST_PROTOCOL))
                            rows[arm].append(row)
        finally:
            env.close()
    for arm, r in rows.items():
        (W / arm / "branches.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r))
    print(f"[t4 grasp states] {count} -> {W}")


# ---------------------------------------------------------------- the two experts
def go(planner, pose, fails: list, name: str, rrt: bool = True) -> int:
    """Screw motion as core/skill.py; if it cannot be planned, RRTConnect (rrt=True). Records a failure in fails."""
    if planner.move_to_pose_with_screw(pose) != -1:
        return 0
    if rrt and planner.move_to_pose_with_RRTConnect(pose) != -1:
        return 0
    fails.append(name)
    return -1


def stage_one(planner, base, gp, rng, z: list, fails: list) -> int:
    """core/skill.py put_blocks_into_boxes _place_cube_in_box after its descent, at grasp pose gp: close, lift 15 cm,
    over the left box, down, open, up. Appends the instructed cube's height after the close and after the lift to z.
    The lift is a screw motion only (it is inside the KEEP steps the datasets use); a later segment falls back to
    RRTConnect. -1 if a segment cannot be planned."""
    import sapien
    cube = base._get_special_cube()
    planner.close_gripper()
    z.append(float(_vec(cube.pose.p, 3)[2]))
    if go(planner, gp * sapien.Pose([0, 0, -0.15]), fails, "lift", rrt=False) == -1:
        return -1
    z.append(float(_vec(cube.pose.p, 3)[2]))
    bp = base.left_box.pose.sp if hasattr(base.left_box.pose, "sp") else base.left_box.pose
    bc = np.array(bp.p)
    dx, dy = rng.uniform(-0.03, 0.03, size=2)
    over = np.array([bc[0] + dx, bc[1] + dy, bc[2] + 0.15])
    down = np.array([bc[0] + dx, bc[1] + dy, bc[2] + 0.055])
    q = _vec(base.agent.tcp.pose.q, 4)
    if go(planner, sapien.Pose(over, q), fails, "over") == -1 or go(planner, sapien.Pose(down, q), fails, "down") == -1:
        return -1
    planner.open_gripper()
    return go(planner, sapien.Pose(down, q) * sapien.Pose([0, 0, -0.10]), fails, "up")


def run(job: dict) -> dict:
    """One segment: reset with the seed and colour, set the moved state, the arm's expert, then (if the expert ran to
    the end) the first KEEP steps replayed to pd_joint_delta_pos with RGB (as cfpo/t4_pairs.py run)."""
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    import time

    import sapien
    from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
    from mani_skill.utils import common

    d = Path(job["dir"])
    d.mkdir(parents=True, exist_ok=True)
    br = pickle.loads(Path(job["state_file"]).read_bytes())
    status = {k: job[k] for k in ("name", "seed", "colour", "t", "kind", "offset_mm")}
    status.update(arm=job["arm"], failed_at=None, planner_ok=False, planner_steps=0, in_left=None, lifted=None, replay_ok=False,
                  frames=0, error=None, start_qpos_err=None, sec_plan=None, sec_replay=None)
    env = None
    t0 = time.time()
    try:
        env = _make_env(job["colour"], d)
        env.reset(seed=int(job["seed"]))
        base = env.unwrapped
        base.set_state_dict(br["state"])

        def replace_last(x, y):
            if isinstance(x, np.ndarray):
                x[-1, :] = y[-1, :]
            else:
                for k in x.keys():
                    replace_last(x[k], y[k])

        replace_last(env._trajectory_buffer.state, common.batch(br["state"]))
        replace_last(env._trajectory_buffer.observation, common.to_numpy(common.batch(base.get_obs())))
        planner = PandaArmMotionPlanningSolver(env, vis=False, base_pose=base.agent.robot.pose,
                                               visualize_target_grasp_pose=False, print_env_info=False)
        rng = np.random.default_rng([5, int(job["seed"])])
        fails: list = []
        if job["arm"] == "ctl":
            gp = grasp_pose(base)
            res = go(planner, gp, fails, "to_grasp", rrt=False)
        else:
            tcp = base.agent.tcp.pose
            gp, res = sapien.Pose(_vec(tcp.p, 3), _vec(tcp.q, 4)), 0
        z: list = []
        if res != -1:
            res = stage_one(planner, base, gp, rng, z, fails)
        status["failed_at"] = fails[0] if fails else None
        ev = base.evaluate()
        status.update(planner_ok=res != -1, planner_steps=int(planner.elapsed_steps),
                      in_left=T4._flag(ev["special_in_left"]), lifted=bool(z and max(z) > 0.06))
        env.flush_trajectory(save=res != -1)
    except Exception as e:  # planner / sim failures
        status["error"] = f"{type(e).__name__}: {e}"
    finally:
        if env is not None:
            env.close()
    status["sec_plan"] = round(time.time() - t0, 1)
    if status["planner_ok"]:
        t1 = time.time()
        T4._truncate(d, T4.KEEP)
        r = subprocess.run([sys.executable, "utils/replay_trajectory.py", "--traj-path", str(d / "trajectory.h5"),
                            "-o", "rgb", "-c", "pd_joint_delta_pos", "-b", "physx_cpu", "--save-traj",
                            "--use-first-env-state", "--allow-failure", "--no-verbose"],
                           capture_output=True, text=True, cwd=REPO, env={**os.environ, "OMP_NUM_THREADS": "1"})
        (d / "replay.log").write_text(r.stdout[-4000:] + r.stderr[-4000:])
        status["replay_ok"] = "1/1=100" in r.stdout and (d / T4.RGB_H5).exists()
        if status["replay_ok"]:
            import h5py
            with h5py.File(d / T4.RGB_H5) as f:
                status["frames"] = int(f["traj_0"]["actions"].shape[0])
                q0 = f["traj_0"]["obs"]["agent"]["qpos"][0]
            status["start_qpos_err"] = float(np.abs(np.asarray(q0, np.float64).reshape(-1)[:9]
                                                    - np.asarray(br["qpos"], np.float64).reshape(-1)[:9]).max())
            status["replay_ok"] = status["frames"] >= T4.H
        status["sec_replay"] = round(time.time() - t1, 1)
    if not status["replay_ok"]:
        for f in d.glob("trajectory*"):
            f.unlink()
    (d / "status.json").write_text(json.dumps(status) + "\n")
    return status


def relabel(arm: str, procs: int, limit: int | None) -> None:
    b = W / arm
    rows = [json.loads(x) for x in (b / "branches.jsonl").read_text().splitlines() if x][:limit]
    jobs = [{**r, "arm": arm, "dir": str(b / "relabel" / r["name"]), "state_file": str(b / "states" / f"{r['name']}.pkl")}
            for r in rows]
    todo = [j for j in jobs if not (Path(j["dir"]) / "status.json").exists()]
    print(f"[t4 grasp relabel {arm}] {len(jobs)} states, {len(jobs) - len(todo)} done already", flush=True)
    with mp.get_context("spawn").Pool(procs, maxtasksperchild=1) as pool:
        for i, s in enumerate(pool.imap_unordered(run, todo), 1):
            print(f"[t4 grasp relabel {arm} {i}/{len(todo)}] {s['name']} plan {s['planner_ok']} in_left {s['in_left']} "
                  f"lifted {s['lifted']} failed_at {s.get('failed_at')} replay {s['replay_ok']} frames {s['frames']} ({s['sec_plan']} + "
                  f"{s['sec_replay']} s)" + (f" ERROR {s['error']}" if s["error"] else ""), flush=True)
    st = [json.loads((Path(j["dir"]) / "status.json").read_text()) for j in jobs]
    for kind in ("high", "side"):
        g = [s for s in st if s["kind"] == kind]
        if g:
            print(f"[t4 grasp relabel {arm}] {kind}: {len(g)}  planned {np.mean([s['planner_ok'] for s in g]):.2f}  "
                  f"in left box {np.mean([bool(s['in_left']) for s in g]):.2f}  "
                  f"lifted {np.mean([bool(s['lifted']) for s in g]):.2f}  replay {np.mean([s['replay_ok'] for s in g]):.2f}")


def build(arm: str) -> None:
    T4.W = W
    T4.build(arm)


def pairs() -> None:
    import glob

    import pandas as pd
    from cfpo.t3_aim import held_seeds
    rows = [json.loads(x) for x in (W / "ctl" / "branches.jsonl").read_text().splitlines() if x]
    start = {}
    for arm in ("ctl", "rej"):
        names = json.loads((W / f"dataset_{arm}/t3_segments.json").read_text())
        df = pd.concat([pd.read_parquet(f, columns=["index", "episode_index", "frame_index"])
                        for f in glob.glob(str(W / f"dataset_{arm}/data/**/*.parquet"), recursive=True)])
        first = df[df.frame_index == 0].set_index("episode_index")["index"]
        start[arm] = {n: int(first[i]) for i, n in enumerate(names)}
    held = held_seeds([r["seed"] for r in rows])
    count = {k: 0 for k in ("states", "no_status", "chosen_fail", "rejected_in_left", "no_segment", "kept")}
    rec, by_kind = {"aim_train": [], "aim_held": []}, {"high": 0, "side": 0}
    for r in rows:
        count["states"] += 1
        st = {arm: W / arm / "relabel" / r["name"] / "status.json" for arm in ("ctl", "rej")}
        st = {arm: json.loads(p.read_text()) if p.exists() else None for arm, p in st.items()}
        if not all(s and s["replay_ok"] for s in st.values()):
            count["no_status"] += 1
            continue
        if not st["ctl"]["in_left"]:
            count["chosen_fail"] += 1
            continue
        if st["rej"]["in_left"]:
            count["rejected_in_left"] += 1
            continue
        if r["name"] not in start["ctl"] or r["name"] not in start["rej"]:
            count["no_segment"] += 1
            continue
        count["kept"] += 1
        by_kind[r["kind"]] += 1
        code = abs(r["offset_mm"]) if r["kind"] == "high" else -abs(r["offset_mm"])
        rec["aim_held" if r["seed"] in held else "aim_train"].append(
            [start["ctl"][r["name"]], start["rej"][r["name"]], r["seed"], r["colour"], code])
    (W / "pairs.json").write_text(json.dumps(rec) + "\n")
    txt = f"counts {count}\nkept by kind {by_kind}\ntrain {len(rec['aim_train'])} held {len(rec['aim_held'])}\n"
    (W / "pairs.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("arm", nargs="?")
    p.add_argument("--procs", type=int, default=12)
    p.add_argument("--limit", type=int, default=None, help="states: demos per colour; relabel: states")
    a = p.parse_args()
    if a.cmd == "states":
        states(a.limit)
    elif a.cmd == "relabel":
        relabel(a.arm, a.procs, a.limit)
    elif a.cmd == "build":
        build(a.arm)
    elif a.cmd == "pairs":
        pairs()
    else:
        sys.exit(__doc__)
