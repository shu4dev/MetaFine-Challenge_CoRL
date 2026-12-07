"""T4 (put_blocks_into_boxes red / blue / green): branch states, planner labels for the instructed and another colour,
the two datasets and the branch pairs. Port of cfpo/t1_pairs.py (README_CFPO.md, "Porting to T4").

    PYTHONPATH=. python cfpo/t4_pairs.py states             # -> $T4_CF/{ctl,cf}/branches.jsonl + states/*.pkl
    PYTHONPATH=. python cfpo/t4_pairs.py relabel ctl|cf [--procs 4] [--limit N]
    PYTHONPATH=. python cfpo/t4_pairs.py build ctl|cf       # -> $T4_CF/dataset_ctl, dataset_cf (LeRobot)
    PYTHONPATH=. python cfpo/t4_pairs.py pairs              # -> $T4_CF/pairs.json (branch_train / branch_held)

$T4_CF defaults to outputs/cfpo/t4/data/cf. The states come from the 300 organizer source demos
(demos/CoRL/put_blocks_into_boxes/<colour>/put_blocks_<colour>.h5, pd_joint_pos, with env_states), so no RGB h5 is
needed. Branch frames per demo: 0, g // 6, g // 3, g // 2 and 2 g // 3, g = the first frame whose gripper command
closes (the first grasp, always of the instructed cube). All of them are in the env's stage 0, so reset + set_state
gives the right stage counter.

ctl = the planner (core.skill.put_blocks_into_boxes) with the demo's own colour, cf = with another colour, from the
same state. T4 has three colours, so cf takes ONE of the two others per state, drawn from a generator keyed by
(593, seed, t); the pair list carries it as a 5th field (look/pref_loss.py branch_batch swaps the word to it).
The planner must finish the whole task (official success) for a segment to count, but only the first KEEP planner
steps are replayed to pd_joint_delta_pos with RGB: the pairs use the first frame and the first H actions of each
segment, and a full 500-step replay per branch would cost about 8x the rendering and disk (KEEP 60 -> ~61 frames, ~20 MB).
A pair is kept when both segments exist and their first 25 arm actions differ (>= 0.05). 30 scenes are held out
(generator seed 593), 10 per colour on average.

Note: the env places the cubes in fixed slots (red, blue, green along y; core/env.py PutBlocksInBox
_initialize_episode), so in T4 each colour word also names a fixed region of the table.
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
W = Path(os.environ.get("T4_CF") or REPO / "outputs/cfpo/t4/data/cf").resolve()
G = REPO / "demos/CoRL/put_blocks_into_boxes"
COLOURS = ("red", "blue", "green")
TASK = {c: f"Place the {c} cube in the left-hand box and the remaining cubes in the right-hand box." for c in COLOURS}
RGB_H5 = "trajectory.rgb.pd_joint_delta_pos.physx_cpu.h5"
H = 50
KEEP = int(os.environ.get("T4_KEEP", 60))    # planner steps replayed with RGB (>= H after the delta conversion)
N_HELD = 30
REASONS = ("start", "sixth", "third", "half", "two_thirds")
QPOS = slice(13, 22)  # articulation state = root pose (7) + root velocity (6) + qpos (9) + qvel (9)


def _index(x, t):
    return {k: _index(v, t) for k, v in x.items()} if hasattr(x, "items") else np.asarray(x[t])


def other_colour(seed: int, t: int, own: str) -> str:
    rest = [c for c in COLOURS if c != own]
    return rest[int(np.random.default_rng([593, int(seed), int(t)]).integers(2))]


def states(colours=COLOURS) -> None:
    import h5py
    rows = {"ctl": [], "cf": []}
    for colour in colours:
        base = G / colour / f"put_blocks_{colour}"
        episodes = json.loads(base.with_suffix(".json").read_text())["episodes"]
        with h5py.File(base.with_suffix(".h5")) as f:
            for e in episodes:
                seed, tr = int(e["episode_seed"]), f[f"traj_{e['episode_id']}"]
                g = int(np.argmax(tr["actions"][:, 7] < 0))
                assert g > 6, f"{colour} {seed}: gripper closes at {g}"
                ts = (0, g // 6, g // 3, g // 2, 2 * g // 3)
                for t in dict.fromkeys(ts):
                    state = _index(tr["env_states"], t)
                    st = {"state": state, "qpos": state["articulations"]["panda_wristcam"][QPOS]}
                    for arm, instr in (("ctl", colour), ("cf", other_colour(seed, t, colour))):
                        name = f"{instr}_{seed}_t{t:03d}"
                        d = W / arm / "states"
                        d.mkdir(parents=True, exist_ok=True)
                        (d / f"{name}.pkl").write_bytes(pickle.dumps(st))
                        rows[arm].append({"name": name, "seed": seed, "colour": instr, "own": colour, "t": t,
                                          "reason": REASONS[ts.index(t)], "episode_id": int(e["episode_id"]), "g": g})
    for arm, r in rows.items():
        (W / arm / "branches.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r))
    print(f"[t4 states] {len(rows['ctl'])} branch states x 2 arms -> {W}")


def _flag(v) -> bool:
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return bool(np.asarray(v).reshape(-1)[0])


def _truncate(d: Path, keep: int) -> int:
    """trajectory.{h5,json} -> its first `keep` actions (the full one is kept as trajectory_full.*). Returns the
    number of planner steps."""
    import h5py
    for ext in (".h5", ".json"):
        (d / f"trajectory{ext}").rename(d / f"trajectory_full{ext}")
    with h5py.File(d / "trajectory_full.h5") as src, h5py.File(d / "trajectory.h5", "w") as dst:
        n = src["traj_0/actions"].shape[0]
        k = min(keep, n)

        def copy(s, out):
            for name, v in s.items():
                if isinstance(v, h5py.Group):
                    copy(v, out.create_group(name))
                else:   # per-step arrays have n rows (actions, flags) or n + 1 (states, observations)
                    out.create_dataset(name, data=v[:k + (v.shape[0] - n)] if v.ndim and v.shape[0] in (n, n + 1)
                                       else v[()])
        copy(src["traj_0"], dst.create_group("traj_0"))
    meta = json.loads((d / "trajectory_full.json").read_text())
    meta["episodes"][0]["elapsed_steps"] = k
    (d / "trajectory.json").write_text(json.dumps(meta))
    return n


def run(job: dict) -> dict:
    """dagger/relabel.py run() for put_blocks_into_boxes: reset with the seed and the instructed colour, set the branch
    state, the demo planner for that colour (must reach official success), then the first KEEP steps replayed to
    pd_joint_delta_pos with RGB, cameras as in the organizer replay (512 x 512, base fov 1.0)."""
    sys.path.insert(0, str(REPO))
    os.chdir(REPO)
    import time

    import gymnasium as gym
    import core.env  # noqa: F401
    from core.common import MP_SOLUTIONS
    from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
    from mani_skill.utils import common
    from mani_skill.utils.wrappers.record import RecordEpisode

    d = Path(job["dir"])
    d.mkdir(parents=True, exist_ok=True)
    br = pickle.loads(Path(job["state_file"]).read_bytes())
    status = {k: job[k] for k in ("name", "seed", "colour", "own", "t", "reason")}
    status.update(planner_ok=False, planner_steps=0, replay_ok=False, frames=0, error=None, start_qpos_err=None,
                  stage_after=None, sec_plan=None, sec_replay=None)
    env = None
    t0 = time.time()
    try:
        env = gym.make("put_blocks_into_boxes", obs_mode="none", control_mode="pd_joint_pos", render_mode="rgb_array",
                       sensor_configs=dict(shader_pack="default", width=512, height=512, base_camera={"fov": 1.0}),
                       human_render_camera_configs=dict(shader_pack="default"),
                       viewer_camera_configs=dict(shader_pack="default"),
                       sim_backend="physx_cpu", special_cube=job["colour"])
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
        res = MP_SOLUTIONS["put_blocks_into_boxes"](planner)
        ev = base.evaluate()
        ok = res != -1 and _flag(res[4].get("success", False)) and _flag(ev["success"])
        status.update(planner_ok=bool(ok), planner_steps=int(planner.elapsed_steps),
                      stage_after=int(np.asarray(ev["stage_id"]).reshape(-1)[0]))
        env.flush_trajectory(save=ok)
    except Exception as e:  # planner / sim failures
        status["error"] = f"{type(e).__name__}: {e}"
    finally:
        if env is not None:
            env.close()
    status["sec_plan"] = round(time.time() - t0, 1)
    if status["planner_ok"]:
        t1 = time.time()
        _truncate(d, KEEP)
        r = subprocess.run([sys.executable, "utils/replay_trajectory.py", "--traj-path", str(d / "trajectory.h5"),
                            "-o", "rgb", "-c", "pd_joint_delta_pos", "-b", "physx_cpu", "--save-traj",
                            "--use-first-env-state", "--allow-failure", "--no-verbose"],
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
            status["replay_ok"] = status["frames"] >= H
        status["sec_replay"] = round(time.time() - t1, 1)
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
    print(f"[t4 relabel {arm}] {len(jobs)} branches, {len(jobs) - len(todo)} done already", flush=True)
    mp.set_start_method("spawn")
    with mp.Pool(procs, maxtasksperchild=1) as pool:
        for i, s in enumerate(pool.imap_unordered(run, todo), 1):
            print(f"[t4 relabel {arm} {i}/{len(todo)}] {s['name']} planner {s['planner_ok']} replay {s['replay_ok']} "
                  f"frames {s['frames']} ({s['sec_plan']} + {s['sec_replay']} s)"
                  + (f" ERROR {s['error']}" if s["error"] else ""), flush=True)
    st = [json.loads((Path(j["dir"]) / "status.json").read_text()) for j in jobs]
    for reason in REASONS:
        g = [s for s in st if s["reason"] == reason]
        if g:
            print(f"[t4 relabel {arm}] {reason:<10} {len(g)}  planner {np.mean([s['planner_ok'] for s in g]):.2f}  "
                  f"replay {np.mean([s['replay_ok'] for s in g]):.2f}")


def build(arm: str) -> None:
    sys.path.insert(0, str(REPO))
    import dagger.build_dataset as B
    B.TASK = TASK      # convert() takes the colour from the segment name ("<colour>_<seed>_t<t>")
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
    print(f"[t4 build {arm}] {len(dirs)} segments -> {out}")


def pairs() -> None:
    """[ctl global index, cf global index, seed, own colour, cf colour] for every state whose two segments both exist
    and whose chunks differ (max |delta| over arm dims and steps 0-24 >= 0.05, as look/pref_br.py)."""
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
    scenes = sorted({int(n.split("_")[1]) for n in tab["ctl"]})
    held = set(np.random.default_rng(593).permutation(scenes)[:N_HELD].tolist())
    rec = {"train": [], "branch_train": [], "branch_held": []}
    drop = short = missing = 0
    for name, (i, act_c, n_c) in tab["ctl"].items():
        own, seed, t = name.split("_")
        other = other_colour(int(seed), int(t[1:]), own)
        cname = f"{other}_{seed}_{t}"
        if cname not in tab["cf"]:
            missing += 1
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
        rec["branch_held" if int(seed) in held else "branch_train"].append([i, j, int(seed), own, other])
    (W / "pairs.json").write_text(json.dumps(rec) + "\n")
    print(f"[t4 pairs] train {len(rec['branch_train'])}, held {len(rec['branch_held'])} ({len(held)} scenes); "
          f"no cf segment {missing}, dropped equal {drop}, shorter than {H} frames {short}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd")
    p.add_argument("arm", nargs="?")
    p.add_argument("--procs", type=int, default=14)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--colours", nargs="+", default=COLOURS, help="states: source demos to use (tests)")
    a = p.parse_args()
    if a.cmd == "states":
        states(tuple(a.colours))
    elif a.cmd == "relabel":
        relabel(a.arm, a.procs, a.limit)
    elif a.cmd == "build":
        build(a.arm)
    elif a.cmd == "pairs":
        pairs()
