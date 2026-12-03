#!/usr/bin/env python3
"""Expert labels for DAgger: from each branch state (dagger/branches.py) run the T3 motion-planning
expert to success, then replay it into the training format.

    python dagger/relabel.py <branches dir> [--procs 16]

For each branch, in its own process:
  1. a pd_joint_pos env (obs none, 512 px / FOV 70 cameras as in record.py) is reset with the
     episode's seed and colour, so the slider colours and switch pose match, and set to the
     branch state; the recorded trajectory starts from that state (as replay_trajectory.py does)
  2. core.skill.toggle_switch, the planner that made the original demos, finishes the task from
     there (RRT to the pre-grasp pose plans from the current joint positions)
  3. utils/replay_trajectory.py --use-first-env-state replays it to pd_joint_delta_pos with RGB
     observations: trajectory.rgb.pd_joint_delta_pos.physx_cpu.h5, what dagger/build_dataset.py reads
Writes <branches dir>/relabel/<name>/status.json for every branch (kept on failure, for the stats)
and prints success rates by branch reason. Branches with a status.json are skipped on a rerun.
--videos N also writes <branches dir>/videos/<name>.mp4 (base | hand camera) for N labelled segments.

--keep-gripper: the planner starts every branch with an OPEN gripper command and closes it only at
the pre-grasp pose, so from a state where the policy has already closed the gripper the label is
"open fully, back off, close again", which the original demos never do (their gripper command
changes sign once). With the flag, a branch whose gripper is closing or closed (finger width below
--closed-width) keeps the CLOSED command throughout. Off by default: round-1 data of the d / dkp /
dcrop arms was made without it (dagger/run.sh passes it for the fixed arms).
status.json also records the gripper width at the branch and start_qpos_err, the largest joint
difference between the branch state and the first frame of the replayed segment.

--expert module:function replaces the demo planner with another expert of the same signature
(planner, part_name=..., **kwargs) -> -1 | last env.step result; --expert-kwargs passes it a JSON dict.
look/expert.py:toggle_switch_look is one ("look, then choose", look/README.md).
"""
from __future__ import annotations

import argparse
import importlib
import json
import multiprocessing as mp
import os
import pickle
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RGB_H5 = "trajectory.rgb.pd_joint_delta_pos.physx_cpu.h5"


def _flag(v) -> bool:
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    import numpy as np
    return bool(np.asarray(v).reshape(-1)[0])


def run(job: dict) -> dict:
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    import gymnasium as gym
    import numpy as np
    import core.env  # noqa: F401  registers envs
    from core.common import MP_SOLUTIONS
    from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
    from mani_skill.utils import common
    from mani_skill.utils.wrappers.record import RecordEpisode

    d = Path(job["dir"])
    d.mkdir(parents=True, exist_ok=True)
    br = pickle.loads(Path(job["state_file"]).read_bytes())
    status = {k: job[k] for k in ("name", "seed", "colour", "t", "reason")}
    status.update(planner_ok=False, other_toggled=None, planner_steps=0, replay_ok=False, frames=0, error=None,
                  gripper_width0=None, kept_closed=False, start_qpos_err=None,
                  expert=job.get("expert") or "core.skill:toggle_switch", expert_kwargs=job.get("expert_kwargs") or {})
    env = None
    try:
        env = gym.make("toggle_switch_table", obs_mode="none", control_mode="pd_joint_pos", render_mode="rgb_array",
                       sensor_configs=dict(shader_pack="default", width=512, height=512,
                                           base_camera={"fov": 1.2217304763960306}),
                       human_render_camera_configs=dict(shader_pack="default"),
                       viewer_camera_configs=dict(shader_pack="default"),
                       sim_backend="physx_cpu", object_name="100920", part_name="button", target_switch=job["colour"])
        env = RecordEpisode(env, output_dir=str(d), trajectory_name="trajectory", save_video=False,
                            record_reward=False, video_fps=30, save_on_reset=False)
        env.reset(seed=int(job["seed"]))
        base = env.unwrapped
        base.set_state_dict(br["state"])

        def replace_last(x, y):  # RecordEpisode saved the reset state as step 0; make it the branch state
            if isinstance(x, np.ndarray):
                x[-1, :] = y[-1, :]
            else:
                for k in x.keys():
                    replace_last(x[k], y[k])

        replace_last(env._trajectory_buffer.state, common.batch(br["state"]))
        replace_last(env._trajectory_buffer.observation, common.to_numpy(common.batch(base.get_obs())))

        planner = PandaArmMotionPlanningSolver(env, vis=False, base_pose=base.agent.robot.pose,
                                               visualize_target_grasp_pose=False, print_env_info=False)
        width = float(common.to_numpy(base.agent.robot.get_qpos()).reshape(-1)[7:9].sum())
        status["gripper_width0"] = round(width, 4)
        if job["keep_gripper"] and width < job["closed_width"]:
            planner.gripper_state = planner.CLOSED   # follow_path sends this with every waypoint
            status["kept_closed"] = True
        if job.get("expert"):
            module, _, fn = job["expert"].partition(":")
            expert = getattr(importlib.import_module(module), fn)
        else:
            expert = MP_SOLUTIONS["toggle_switch"]
        res = expert(planner, part_name="button", **(job.get("expert_kwargs") or {}))
        ok = res != -1 and _flag(res[4].get("success", False))
        ev = base.evaluate()
        status.update(planner_ok=bool(ok), planner_steps=int(planner.elapsed_steps),
                      other_toggled=_flag(ev["blue_toggled" if job["colour"] == "red" else "red_toggled"]))
        env.flush_trajectory(save=ok)
    except Exception as e:  # planner / sim failures
        status["error"] = f"{type(e).__name__}: {e}"
    finally:
        if env is not None:
            env.close()

    if status["planner_ok"]:
        r = subprocess.run([sys.executable, "utils/replay_trajectory.py", "--traj-path", str(d / "trajectory.h5"),
                            "-o", "rgb", "-c", "pd_joint_delta_pos", "-b", "physx_cpu", "--save-traj",
                            "--use-first-env-state", "--no-verbose",
                            *(["--allow-failure"] if job.get("keep_failed") else [])],
                           capture_output=True, text=True, cwd=REPO, env={**os.environ, "OMP_NUM_THREADS": "1"})
        (d / "replay.log").write_text(r.stdout[-4000:] + r.stderr[-4000:])
        status["replay_ok"] = "1/1=100" in r.stdout and (d / RGB_H5).exists()   # with --keep-failed: saved, not succeeded
        if status["replay_ok"]:
            import h5py
            with h5py.File(d / RGB_H5) as f:
                status["frames"] = int(f["traj_0"]["actions"].shape[0])
                q0 = f["traj_0"]["obs"]["agent"]["qpos"][0]
            if job.get("branch_qpos") is not None:
                status["start_qpos_err"] = float(np.abs(np.asarray(q0, np.float64).reshape(-1)[:9]
                                                        - np.asarray(job["branch_qpos"], np.float64)[:9]).max())
    if not status["replay_ok"]:
        for f in d.glob("trajectory*"):
            f.unlink()
    (d / "status.json").write_text(json.dumps(status) + "\n")
    return status


def add_branch_qpos(branches: Path, jobs: list[dict]) -> None:
    """Robot qpos at each branch: stored in the state file by dagger/branches.py, else taken from the
    rollout it branched from (state files written before branches.py stored it); each rollout is read once."""
    rollout, rec = None, None
    for j in sorted(jobs, key=lambda j: (j["colour"], j["seed"])):
        st = pickle.loads(Path(j["state_file"]).read_bytes())
        j["branch_qpos"] = None
        if st.get("qpos") is not None:
            j["branch_qpos"] = [float(x) for x in st["qpos"]]
            continue
        path = branches / "rollouts" / f"{j['colour']}_{j['seed']}.pkl"
        if path != rollout:
            rollout, rec = path, (pickle.loads(path.read_bytes()) if path.exists() else None)
        if rec is not None:
            j["branch_qpos"] = [float(x) for x in rec["qpos"][int(j["t"])]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("branches", type=Path, help="dagger/branches.py output dir")
    p.add_argument("--procs", type=int, default=16)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--videos", type=int, default=0, help="write mp4s of this many labelled segments")
    p.add_argument("--keep-gripper", action="store_true",
                   help="keep the gripper closed when the branch state has it closing/closed (see above)")
    p.add_argument("--closed-width", type=float, default=0.07,
                   help="finger width (m, both fingers; fully open 0.08) below which the gripper counts as closing")
    p.add_argument("--expert", default=None, help="module:function of another expert (default: the demo planner)")
    p.add_argument("--expert-kwargs", default="{}", help="JSON keyword arguments for --expert")
    p.add_argument("--keep-failed", action="store_true",
                   help="replay with --allow-failure, keeping segments that end without success (research iter-021 rejected aim segments; their outcome is read from the h5); off by default")
    args = p.parse_args()

    rows = [json.loads(line) for line in (args.branches / "branches.jsonl").read_text().splitlines() if line]
    rows = rows[: args.limit]
    out = args.branches / "relabel"
    jobs = [{**r, "dir": str(out / r["name"]), "state_file": str(args.branches / "states" / f"{r['name']}.pkl"),
             "keep_gripper": args.keep_gripper, "closed_width": args.closed_width,
             "expert": args.expert, "expert_kwargs": json.loads(args.expert_kwargs),
             "keep_failed": args.keep_failed} for r in rows]
    todo = [j for j in jobs if not (Path(j["dir"]) / "status.json").exists()]
    add_branch_qpos(args.branches, todo)
    print(f"[relabel] {len(jobs)} branches, {len(jobs) - len(todo)} done already", flush=True)
    mp.set_start_method("spawn")
    with mp.Pool(args.procs, maxtasksperchild=1) as pool:
        for i, s in enumerate(pool.imap_unordered(run, todo), 1):
            print(f"[relabel {i}/{len(todo)}] {s['name']} ({s['reason']}): planner {s['planner_ok']} "
                  f"replay {s['replay_ok']} frames {s['frames']}" + (f" ERROR {s['error']}" if s["error"] else ""),
                  flush=True)

    stats = [json.loads((Path(j["dir"]) / "status.json").read_text()) for j in jobs
             if (Path(j["dir"]) / "status.json").exists()]
    kept = sum(bool(s.get("kept_closed")) for s in stats)
    errs = [s["start_qpos_err"] for s in stats if s.get("start_qpos_err") is not None]
    print(f"[relabel] gripper kept closed in {kept}/{len(stats)} branches (--keep-gripper {args.keep_gripper}); "
          f"segment start vs branch qpos: max err {max(errs) if errs else float('nan'):.2e} over {len(errs)}")
    print("[relabel] reason        n  planner  replay  other_toggled_after  frames")
    for reason in sorted({s["reason"] for s in stats}) + ["ALL"]:
        g = [s for s in stats if reason in ("ALL", s["reason"])]
        ok = [s for s in g if s["replay_ok"]]
        print(f"[relabel] {reason:<12} {len(g):>4}  {sum(s['planner_ok'] for s in g) / len(g):6.1%}  "
              f"{len(ok) / len(g):6.1%}  {sum(bool(s['other_toggled']) for s in g):>6}  "
              f"{sum(s['frames'] for s in ok):>8}")
    if args.videos:
        write_videos(args.branches, [s["name"] for s in stats if s["replay_ok"]][: args.videos])


def write_videos(branches: Path, names: list[str]) -> None:
    import h5py
    import numpy as np

    sys.path.insert(0, str(REPO))
    from utils.eval_common import save_rgb_video

    for name in names:
        with h5py.File(branches / "relabel" / name / RGB_H5) as f:
            obs = f["traj_0"]["obs"]["sensor_data"]
            frames = np.concatenate([obs["base_camera"]["rgb"][:], obs["hand_camera"]["rgb"][:]], axis=2)
        print(f"[relabel] video {save_rgb_video(list(frames), branches / 'videos' / f'{name}.mp4', fps=20)}")


if __name__ == "__main__":
    main()
