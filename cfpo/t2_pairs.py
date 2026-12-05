"""T2 (grasp_move_mug left / right / forward, K = 3): branch states, planner moves in all three directions, the two
datasets and the branch pairs. cfpo/t1_pairs.py for three options.

    PYTHONPATH=. python cfpo/t2_pairs.py states             # -> $T2_CF/{ctl,cf}/branches.jsonl + states/*.pkl
    PYTHONPATH=. python cfpo/t2_pairs.py relabel ctl|cf [--procs 8]
    PYTHONPATH=. python cfpo/t2_pairs.py build ctl|cf       # -> $T2_CF/dataset_ctl, dataset_cf (LeRobot)
    PYTHONPATH=. python cfpo/t2_pairs.py pairs              # -> $T2_CF/pairs.json (branch_train / branch_held)

$T2_CF defaults to outputs/cfpo/t2/data/cf. One branch state per organizer demo (300, one seed each): lift completion /
move onset = the frame after the grasp where the TCP height peaks (the arm rests there between the lift and the move;
the mug swings about 7 cm towards the robot during the lift, so its XY is no marker). From it the planner
(core.skill.move_to_direction, gripper kept closed, RRTConnect when the screw plan fails) moves the mug 10 cm in each of
the three directions, then holds (arm still, gripper closed) up to 55 steps. ctl = the demo's own direction, cf = the
two others (folders {other}_{seed}_t{t:03d}_from_{own}). A continuation counts when its replay ends grasped and
eval/eval_grasp_move_mug.py:_classify_xy gives its direction. A state is kept when all three count and every two of
them differ (>= 0.05) in the first 25 arm actions. pairs.json entries: [ctl index, cf index, seed, own instruction,
other instruction], two per state; 20 scenes held out (generator seed 593); training states capped to the same count
per own direction, so the six ordered direction pairs are balanced.
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
W = Path(os.environ.get("T2_CF") or REPO / "outputs/cfpo/t2/data/cf").resolve()
G = REPO / "demos/CoRL/grasp_move_mug"
CFG = yaml.safe_load((REPO / "eval/configs/grasp_move_mug.yaml").read_text())
DIRS = ("left", "right", "forward")
TASK = CFG["variants"]                                   # direction -> instruction
GRAPH = CFG["task_graphs"]                               # direction -> configs/t2_mug_move_<dir>.yaml
RGB_H5 = "trajectory.rgb.pd_joint_delta_pos.physx_cpu.h5"
H, MIN_STEPS, STEP = 50, 55, 0.10


def _index(x, t):
    return {k: _index(v, t) for k, v in x.items()} if hasattr(x, "items") else np.asarray(x[t])


def states() -> None:
    import h5py
    rows = {"ctl": [], "cf": []}
    for own in DIRS:
        base = str(G / f"{own}/grasp_move_mug_{own}.rgb.pd_joint_delta_pos.physx_cpu")
        with h5py.File(base + ".h5") as f:
            for e in json.loads(Path(base + ".json").read_text())["episodes"]:
                seed, tr = int(e["episode_seed"]), f[f"traj_{e['episode_id']}"]
                a, z = tr["actions"][:], tr["obs/extra/tcp_pose"][:, 2]
                g = int(np.argmax(a[:, 7] < 0))
                assert g > 6, f"{own} {seed}: gripper closes at {g}"
                t = g + int(np.argmax(z[g:len(a)]))      # lift peak: rest between the lift and the move
                st = {"state": _index(tr["env_states"], t), "qpos": np.asarray(tr["obs/agent/qpos"][t])}
                for d in DIRS:
                    arm = "ctl" if d == own else "cf"
                    name = f"{d}_{seed}_t{t:03d}" + ("" if d == own else f"_from_{own}")
                    p = W / arm / "states"
                    p.mkdir(parents=True, exist_ok=True)
                    (p / f"{name}.pkl").write_bytes(pickle.dumps(st))
                    rows[arm].append({"name": name, "seed": seed, "colour": d, "own": own, "t": t, "g": g,
                                      "ep": int(e["episode_id"]), "rest": float(np.abs(a[t, :7]).max())})
    for arm, r in rows.items():
        (W / arm / "branches.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r))
    print(f"[t2 states] {len(rows['ctl'])} branch states, {len(rows['cf'])} cf continuations -> {W}")


def _flag(v) -> bool:
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return bool(np.asarray(v).reshape(-1)[0])


def run(job: dict) -> dict:
    """The T2 env of the policy evaluation (task graph of the continuation's direction, contact grasp, any part) with
    obs none / pd_joint_pos, reset with the seed, set to the branch state; move 10 cm with the gripper closed, hold to
    55 steps; replay to pd_joint_delta_pos with RGB; check grasp and direction on the replayed h5."""
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    import sapien
    from core.skill import move_to_direction
    from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
    from mani_skill.utils import common
    from mani_skill.utils.wrappers.record import RecordEpisode
    from utils.eval_setup import make_eval_env

    d = Path(job["dir"])
    d.mkdir(parents=True, exist_ok=True)
    br = pickle.loads(Path(job["state_file"]).read_bytes())
    status = {k: job[k] for k in ("name", "seed", "colour", "own", "t")}
    status.update(planner_ok=False, rrt=False, move_steps=0, planner_steps=0, replay_ok=False, frames=0, moved=None,
                  delta=None, grasped_end=None, error=None, start_qpos_err=None)
    env = None
    try:
        env, graph = make_eval_env(
            {"task_graph": GRAPH[job["colour"]], "obs_mode": "none", "control_mode": "pd_joint_pos",
             "render_mode": "rgb_array", "sim_backend": "physx_cpu",
             "sensor_configs": dict(shader_pack="default", width=512, height=512,
                                    base_camera={"fov": CFG["sensor"]["base_camera_fov"]}),
             "human_render_camera_configs": dict(shader_pack="default"),
             "viewer_camera_configs": dict(shader_pack="default")},
            extra_env_kwargs={"grasped_contact_fallback": True, "eval_require_correct_part": False})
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
        planner.gripper_state = planner.CLOSED              # follow_path sends it with every waypoint
        step = graph.to_chain()[-1]
        assert step["skill"] == "move_to_direction", step
        res = move_to_direction(planner, direction=step["direction"], step=STEP)
        if res == -1:                                         # screw plan failed before any env step
            tcp = base.agent.tcp.pose
            goal = tcp.p.cpu().numpy()[0] + base._move_axis * STEP
            res = planner.move_to_pose_with_RRTConnect(sapien.Pose(p=goal, q=tcp.q.cpu().numpy()[0]))
            status["rrt"] = True
        status["move_steps"] = int(planner.elapsed_steps)
        if res != -1 and planner.elapsed_steps < MIN_STEPS:  # hold: arm at its qpos, gripper closed
            res = planner.close_gripper(t=MIN_STEPS - planner.elapsed_steps)
        ok = res != -1 and _flag(base.evaluate()["success"])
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
                            "--use-first-env-state", "--no-verbose", "--eval-require-correct-part", "False"],
                           capture_output=True, text=True, cwd=REPO, env={**os.environ, "OMP_NUM_THREADS": "1"})
        (d / "replay.log").write_text(r.stdout[-4000:] + r.stderr[-4000:])
        if "1/1=100" in r.stdout and (d / RGB_H5).exists():
            import h5py
            from eval.eval_grasp_move_mug import _classify_xy
            with h5py.File(d / RGB_H5) as f:
                tr = f["traj_0"]
                status["frames"] = int(tr["actions"].shape[0])
                q0 = tr["obs"]["agent"]["qpos"][0]
                mug = tr["env_states"]["articulations"]["8848_object"][:, :3]
                status["grasped_end"] = bool(tr["success"][-1])
            delta = np.asarray(mug[-1] - mug[0], np.float64)
            status.update(moved=_classify_xy(delta), delta=[round(float(x), 4) for x in delta])
            status["start_qpos_err"] = float(np.abs(np.asarray(q0, np.float64).reshape(-1)[:9]
                                                    - np.asarray(br["qpos"], np.float64).reshape(-1)[:9]).max())
            status["replay_ok"] = status["grasped_end"] and status["moved"] == job["colour"]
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
    print(f"[t2 relabel {arm}] {len(jobs)} continuations, {len(jobs) - len(todo)} done already", flush=True)
    mp.set_start_method("spawn")
    with mp.Pool(procs, maxtasksperchild=1) as pool:
        for i, s in enumerate(pool.imap_unordered(run, todo), 1):
            print(f"[t2 relabel {arm} {i}/{len(todo)}] {s['name']} planner {s['planner_ok']} replay {s['replay_ok']} "
                  f"moved {s['moved']} frames {s['frames']}" + (f" ERROR {s['error']}" if s["error"] else ""),
                  flush=True)
    st = [json.loads((Path(j["dir"]) / "status.json").read_text()) for j in jobs]
    for own, d in itertools.product(DIRS, DIRS):
        g = [s for s in st if s["own"] == own and s["colour"] == d]
        if g:
            print(f"[t2 relabel {arm}] from {own:<8} move {d:<8} {len(g):>4}  planner {np.mean([s['planner_ok'] for s in g]):.2f}"
                  f"  rrt {np.mean([s['rrt'] for s in g]):.2f}  ok {np.mean([s['replay_ok'] for s in g]):.2f}  "
                  f"move steps min {min(s['move_steps'] for s in g)}")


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
    print(f"[t2 build {arm}] {len(dirs)} segments -> {out}")


def pairs() -> None:
    """Kept states -> [ctl global index, cf global index, seed, own instruction, other instruction], two per state."""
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
        tab.update({n: (int(start[i]), act, int(length[i])) for i, n in enumerate(names)})
    kept, why = [], {"missing": 0, "short": 0, "equal": 0}
    rows = [json.loads(x) for x in (W / "ctl/branches.jsonl").read_text().splitlines() if x]
    for r in rows:
        names = {d: f"{d}_{r['seed']}_t{r['t']:03d}" + ("" if d == r["own"] else f"_from_{r['own']}") for d in DIRS}
        if any(n not in tab for n in names.values()):
            why["missing"] += 1
            continue
        if min(tab[n][2] for n in names.values()) < H:  # pref_loss.py asserts unpadded chunks
            why["short"] += 1
            continue
        chunk = {d: np.stack([tab[n][1][tab[n][0] + k] for k in range(25)])[:, :7] for d, n in names.items()}
        if min(np.abs(chunk[a] - chunk[b]).max() for a, b in itertools.combinations(DIRS, 2)) < 0.05:
            why["equal"] += 1
            continue
        kept.append((r, {d: tab[n][0] for d, n in names.items()}))
    rng = np.random.default_rng(593)
    held = set(rng.permutation(sorted({r["seed"] for r, _ in kept}))[:20].tolist())
    train = {d: [k for k in kept if k[0]["own"] == d and k[0]["seed"] not in held] for d in DIRS}
    cap = min(len(v) for v in train.values())
    train = {d: [v[i] for i in sorted(rng.permutation(len(v))[:cap])] for d, v in train.items()}

    def entries(ks):
        return [[ix[r["own"]], ix[o], r["seed"], TASK[r["own"]], TASK[o]] for r, ix in ks for o in DIRS if o != r["own"]]

    rec = {"train": [], "branch_train": entries([k for d in DIRS for k in train[d]]),
           "branch_held": entries([k for k in kept if k[0]["seed"] in held])}
    (W / "pairs.json").write_text(json.dumps(rec) + "\n")
    inv = {v: k for k, v in TASK.items()}
    for split in ("branch_train", "branch_held"):
        c = {(inv[e[3]], inv[e[4]]): 0 for e in rec[split]}
        for e in rec[split]:
            c[inv[e[3]], inv[e[4]]] += 1
        print(f"[t2 pairs] {split}: {len(rec[split])} pairs; " + ", ".join(f"{a}->{b} {n}" for (a, b), n in sorted(c.items())))
    print(f"[t2 pairs] states {len(rows)}, kept {len(kept)} (own: "
          + ", ".join(f"{d} {sum(k[0]['own'] == d for k in kept)}" for d in DIRS)
          + f"); dropped: a continuation missing {why['missing']}, shorter than {H} frames {why['short']}, "
          f"two continuations equal {why['equal']}; held scenes {len(held)}, training states per direction {cap}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("arm", nargs="?")
    p.add_argument("--procs", type=int, default=8)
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
