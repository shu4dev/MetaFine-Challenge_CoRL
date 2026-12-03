"""T1 (grasp_part cap / body): branch states, planner labels for both parts, the two datasets and the branch pairs.

    PYTHONPATH=. python cfpo/t1_pairs.py states             # -> $T1_CF/{ctl,cf}/branches.jsonl + states/*.pkl
    PYTHONPATH=. python cfpo/t1_pairs.py relabel ctl|cf [--procs 4]
    PYTHONPATH=. python cfpo/t1_pairs.py build ctl|cf       # -> $T1_CF/dataset_ctl, dataset_cf (LeRobot)
    PYTHONPATH=. python cfpo/t1_pairs.py pairs              # -> $T1_CF/pairs.json (branch_train / branch_held)

$T1_CF defaults to outputs/cfpo/t1/data/cf. The states come from the 200 organizer training demos; the episode ->
seed map is cfpo/data/t1_epseed_{cap,body}.json (lerobot episode -> seed, matched by actions).
Branch frames per demo: 0, g // 6, g // 3, g // 2 and 2 g // 3, g = the first frame whose gripper command closes.
ctl = the planner grasps the demo's own part, cf = the other part, from the same state. A pair is kept when both
segments exist and their first 25 arm actions differ (>= 0.05). 20 scenes are held out (generator seed 593).
Consolidated from research/work/t1/cf.py (iteration 022); the function bodies are unchanged.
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
W = Path(os.environ.get("T1_CF") or REPO / "outputs/cfpo/t1/data/cf").resolve()
G = REPO / "demos/CoRL/grasp_part"
OTHER = {"cap": "body", "body": "cap"}
TASK = {"cap": "Grasp the cap of the bottle", "body": "Grasp the body of the bottle"}
RGB_H5 = "trajectory.rgb.pd_joint_delta_pos.physx_cpu.h5"
H = 50
REASONS = ("start", "sixth", "third", "half", "two_thirds")


def _index(x, t):
    return {k: _index(v, t) for k, v in x.items()} if hasattr(x, "items") else np.asarray(x[t])


def states() -> None:
    import h5py
    rows = {"ctl": [], "cf": []}
    for part in ("cap", "body"):
        base = str(G / f"{part}/grasp_part_{part}.rgb.pd_joint_delta_pos.physx_cpu")
        ids = {e["episode_seed"]: e["episode_id"] for e in json.loads(Path(base + ".json").read_text())["episodes"]}
        seeds = json.loads((REPO / f"cfpo/data/t1_epseed_{part}.json").read_text())
        with h5py.File(base + ".h5") as f:
            for ep, seed in sorted(seeds.items(), key=lambda x: int(x[0])):
                tr = f[f"traj_{ids[seed]}"]
                g = int(np.argmax(tr["actions"][:, 7] < 0))
                assert g > 6, f"{part} {seed}: gripper closes at {g}"
                ts = (0, g // 6, g // 3, g // 2, 2 * g // 3)
                for t in dict.fromkeys(ts):
                    st = {"state": _index(tr["env_states"], t), "qpos": np.asarray(tr["obs/agent/qpos"][t])}
                    for arm, instr in (("ctl", part), ("cf", OTHER[part])):
                        name = f"{instr}_{seed}_t{t:03d}"
                        d = W / arm / "states"
                        d.mkdir(parents=True, exist_ok=True)
                        (d / f"{name}.pkl").write_bytes(pickle.dumps(st))
                        rows[arm].append({"name": name, "seed": int(seed), "colour": instr, "own": part, "t": t,
                                          "reason": REASONS[ts.index(t)],
                                          "ep": int(ep), "g": g})
    for arm, r in rows.items():
        (W / arm / "branches.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r))
    print(f"[t1 states] {len(rows['ctl'])} branch states x 2 arms -> {W}")


def _flag(v) -> bool:
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return bool(np.asarray(v).reshape(-1)[0])


def run(job: dict) -> dict:
    """dagger/relabel.py run() for grasp_part: reset with the seed and the instructed part, set the branch state,
    the demo planner (core.skill.grasp_part) for that part, replay to pd_joint_delta_pos with RGB."""
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    import gymnasium as gym
    import core.env  # noqa: F401
    from core.common import MP_SOLUTIONS
    from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
    from mani_skill.utils import common
    from mani_skill.utils.wrappers.record import RecordEpisode

    d = Path(job["dir"])
    d.mkdir(parents=True, exist_ok=True)
    br = pickle.loads(Path(job["state_file"]).read_bytes())
    status = {k: job[k] for k in ("name", "seed", "colour", "t", "reason")}
    status.update(planner_ok=False, other_toggled=False, planner_steps=0, replay_ok=False, frames=0, error=None,
                  start_qpos_err=None)
    env = None
    try:
        env = gym.make("grasp_part", obs_mode="none", control_mode="pd_joint_pos", render_mode="rgb_array",
                       sensor_configs=dict(shader_pack="default", width=512, height=512,
                                           base_camera={"fov": 1.2217304763960306}),
                       human_render_camera_configs=dict(shader_pack="default"),
                       viewer_camera_configs=dict(shader_pack="default"),
                       sim_backend="physx_cpu", object_name="3558", part_name=job["colour"])
        env = RecordEpisode(env, output_dir=str(d), trajectory_name="trajectory", save_video=False,
                            record_reward=False, video_fps=30, save_on_reset=False)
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
        res = MP_SOLUTIONS["grasp_part"](planner, part_name=job["colour"])
        ok = res != -1 and _flag(res[4].get("success", False)) and _flag(base.evaluate()["success"])
        status.update(planner_ok=bool(ok), planner_steps=int(planner.elapsed_steps))
        env.flush_trajectory(save=ok)
    except Exception as e:  # planner / sim failures
        status["error"] = f"{type(e).__name__}: {e}"
    finally:
        if env is not None:
            env.close()
    if status["planner_ok"]:
        r = subprocess.run([sys.executable, "utils/replay_trajectory.py", "--traj-path", str(d / "trajectory.h5"),
                            "-o", "rgb", "-c", "pd_joint_delta_pos", "-b", "physx_cpu", "--save-traj",
                            "--use-first-env-state", "--no-verbose"],
                           capture_output=True, text=True, cwd=REPO, env={**os.environ, "OMP_NUM_THREADS": "1"})
        (d / "replay.log").write_text(r.stdout[-4000:] + r.stderr[-4000:])
        status["replay_ok"] = "1/1=100" in r.stdout and (d / RGB_H5).exists()
        if status["replay_ok"]:
            import h5py
            with h5py.File(d / RGB_H5) as f:
                status["frames"] = int(f["traj_0"]["actions"].shape[0])
                q0 = f["traj_0"]["obs"]["agent"]["qpos"][0]
            status["start_qpos_err"] = float(np.abs(np.asarray(q0, np.float64).reshape(-1)[:9]
                                                    - np.asarray(br["qpos"], np.float64).reshape(-1)[:9]).max())
    if not status["replay_ok"]:
        for f in d.glob("trajectory*"):
            f.unlink()
    (d / "status.json").write_text(json.dumps(status) + "\n")
    return status


def relabel(arm: str, procs: int, limit: int | None) -> None:
    b = W / arm
    rows = [json.loads(x) for x in (b / "branches.jsonl").read_text().splitlines() if x][:limit]
    jobs = [{**r, "dir": str(b / "relabel" / r["name"]), "state_file": str(b / "states" / f"{r['name']}.pkl")}
            for r in rows]
    todo = [j for j in jobs if not (Path(j["dir"]) / "status.json").exists()]
    print(f"[t1 relabel {arm}] {len(jobs)} branches, {len(jobs) - len(todo)} done already", flush=True)
    mp.set_start_method("spawn")
    with mp.Pool(procs, maxtasksperchild=1) as pool:
        for i, s in enumerate(pool.imap_unordered(run, todo), 1):
            print(f"[t1 relabel {arm} {i}/{len(todo)}] {s['name']} planner {s['planner_ok']} replay {s['replay_ok']} "
                  f"frames {s['frames']}" + (f" ERROR {s['error']}" if s["error"] else ""), flush=True)
    st = [json.loads((Path(j["dir"]) / "status.json").read_text()) for j in jobs]
    for reason in REASONS:
        g = [s for s in st if s["reason"] == reason]
        print(f"[t1 relabel {arm}] {reason:<10} {len(g)}  planner {np.mean([s['planner_ok'] for s in g]):.2f}  "
              f"replay {np.mean([s['replay_ok'] for s in g]):.2f}")


def build(arm: str) -> None:
    sys.path.insert(0, str(REPO))
    import dagger.build_dataset as B
    B.TASK = TASK
    rel = W / arm / "relabel"
    dirs = sorted(d for d in rel.iterdir() if (d / "status.json").exists()
                  and json.loads((d / "status.json").read_text())["replay_ok"])
    out = W / f"dataset_{arm}"
    tmp = B.staging(out)
    B.convert(dirs, tmp, out.name)
    B.fix_meta(tmp, orig=G / "mixed/lerobot")
    (tmp / "t3_segments.json").write_text(json.dumps([d.name for d in dirs]) + "\n")
    (tmp / "t3_scenes.json").write_text(json.dumps([None] * len(dirs)) + "\n")
    tmp.rename(out)
    print(f"[t1 build {arm}] {len(dirs)} segments -> {out}")


def pairs() -> None:
    """[ctl global index, cf global index, seed, own part] for every state whose two segments both exist and whose
    chunks differ (max |delta| over arm dims and steps 0-24 >= 0.05, as look/pref_br.py)."""
    import glob

    import pandas as pd
    tab = {}
    for arm in ("ctl", "cf"):
        names = json.loads((W / f"dataset_{arm}/t3_segments.json").read_text())
        df = pd.concat([pd.read_parquet(f, columns=["index", "episode_index", "frame_index", "action"])
                        for f in glob.glob(str(W / f"dataset_{arm}/data/**/*.parquet"), recursive=True)])
        start = df[df.frame_index == 0].set_index("episode_index")["index"]
        length = df.groupby("episode_index").size()
        act = df.set_index("index")["action"]
        tab[arm] = {n: (int(start[i]), act, int(length[i])) for i, n in enumerate(names)}
    held = set(np.random.default_rng(593).permutation(sorted({int(n.split("_")[1]) for n in tab["ctl"]}))[:20].tolist())
    rec = {"train": [], "branch_train": [], "branch_held": []}
    drop = short = 0
    for name, (i, act_c, n_c) in tab["ctl"].items():
        part, seed, t = name.split("_")
        cname = f"{OTHER[part]}_{seed}_{t}"
        if cname not in tab["cf"]:
            continue
        j, act_f, n_f = tab["cf"][cname]
        if min(n_c, n_f) < H:      # pref_loss.py asserts unpadded chunks
            short += 1
            continue
        a = np.stack([act_c[i + k] for k in range(H)])
        b = np.stack([act_f[j + k] for k in range(H)])
        if np.abs(a[:25, :7] - b[:25, :7]).max() < 0.05:
            drop += 1
            continue
        rec["branch_held" if int(seed) in held else "branch_train"].append([i, j, int(seed), part])
    (W / "pairs.json").write_text(json.dumps(rec) + "\n")
    print(f"[t1 pairs] train {len(rec['branch_train'])}, held {len(rec['branch_held'])} ({len(held)} scenes); "
          f"dropped equal {drop}, shorter than {H} frames {short}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("arm", nargs="?")
    p.add_argument("--procs", type=int, default=14)
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    if a.cmd == "states":
        states()
    elif a.cmd == "relabel":
        relabel(a.arm, a.procs, a.limit)
    elif a.cmd == "build":
        build(a.arm)
    elif a.cmd == "pairs":
        pairs()
