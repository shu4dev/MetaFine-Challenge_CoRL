#!/usr/bin/env python3
"""Why do T4 episodes fail? Replay recorded eval episodes in the simulator and classify the failures.

    CUDA_VISIBLE_DEVICES= python final_study/diagnose_t4.py replay OUT RUN_DIR [RUN_DIR ...] [--procs 8] [--limit N]
    python final_study/diagnose_t4.py summary OUT

RUN_DIR is a model's eval folder (e.g. runs/lab_t4/dev/cfpo_p_s1000); every episodes/*.npz under it is replayed.
Each episode is rebuilt from its seed and instruction colour and the recorded actions are stepped again. The env
settings are those of eval/eval_put_blocks.py (pd_joint_delta_pos, physx_cpu), with state observations, so no
camera is rendered. SAPIEN still needs its render device to load the robot (render_backend "none" segfaults in the
URDF loader), so run with a visible GPU, or with T4_RENDER_BACKEND=cpu (CPU renderer, no GPU at all). The replay must reproduce the recorded TCP path (the max error is reported
per episode; checked on lab-server: 0.0 mm, about 2.3 s per 800-step episode). It adds what the recording lacks:
cube poses and the simulator's grasp flag at every step.

Output OUT/<model>/episodes.csv (one row per episode) and closes.csv (one row per gripper-close command).
A close command is a step whose gripper action turns negative. Its features are taken at that step:
  nearest cube (xy), its xy distance to the TCP, TCP height above that cube's centre, the yaw error between the
  fingers' closing direction and the nearest cube face (0-45 deg), and whether any cube is grasped within the next
  20 steps (agent.is_grasping).
Nothing in the eval folders is changed.
"""
from __future__ import annotations

import argparse
import csv
import glob
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
COLOURS = ("red", "blue", "green")
LEFT_BOX = np.array([0.10, -0.20])
RIGHT_BOX = np.array([0.10, 0.20])
GRASP_WINDOW = 20
_ENVS: dict = {}


def colour_of(instruction: str) -> str:
    for c in COLOURS:
        if f"the {c} cube" in instruction:
            return c
    raise ValueError(instruction)


def quat_yaw(q: np.ndarray) -> np.ndarray:  # wxyz, rotation about z
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def closing_dir_yaw(q: np.ndarray) -> np.ndarray:
    """Yaw of the TCP y axis (the fingers' closing direction) projected on the table."""
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    ry_x = 2 * (x * y - w * z)
    ry_y = 1 - 2 * (x * x + z * z)
    return np.arctan2(ry_y, ry_x)


def face_err_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.degrees(a - b) % 90.0
    return np.minimum(d, 90.0 - d)


def env_for(colour: str):
    if colour not in _ENVS:
        import gymnasium as gym
        import torch
        torch.set_num_threads(1)
        sys.path.insert(0, str(REPO))
        import core.env  # noqa: F401
        from mani_skill.utils.wrappers import CPUGymWrapper
        env = gym.make("put_blocks_into_boxes", obs_mode="state", control_mode="pd_joint_delta_pos",
                       sim_backend="physx_cpu", special_cube=colour, max_episode_steps=800,
                       render_backend=os.environ.get("T4_RENDER_BACKEND", "gpu"))
        _ENVS[colour] = CPUGymWrapper(env, ignore_terminations=True, record_metrics=True)
    return _ENVS[colour]


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy().reshape(-1) if hasattr(x, "detach") else np.asarray(x).reshape(-1)


def replay(path: str) -> dict:
    z = np.load(path)
    act, tcp_rec = z["action"], z["tcp_pose"]
    instr = str(z["instruction"])
    colour, seed = colour_of(instr), int(z["seed"])
    env = env_for(colour)
    base = env.unwrapped
    env.reset(seed=seed)
    cubes = [base.red_cube, base.blue_cube, base.green_cube]
    T = len(act)
    tcp = np.zeros((T, 7), np.float32)
    cube = np.zeros((T, 3, 7), np.float32)
    grasp = np.zeros((T, 3), bool)
    cube0 = np.stack([_np(c.pose.raw_pose) for c in cubes])
    info = {}
    for t in range(T):
        _, _, _, _, info = env.step(act[t])
        tcp[t] = _np(base.agent.tcp.pose.raw_pose)
        for i, c in enumerate(cubes):
            cube[t, i] = _np(c.pose.raw_pose)
            grasp[t, i] = bool(_np(base.agent.is_grasping(c))[0])
    ev = base.evaluate()
    end = {k: bool(_np(ev[k])[0]) for k in ("red_in_left", "blue_in_left", "green_in_left",
                                            "other0_in_right", "other1_in_right", "success")}
    end["stage_id"] = int(_np(ev["stage_id"])[0])
    n = min(T, len(tcp_rec))
    err = float(np.abs(tcp[:n, :3] - tcp_rec[:n, :3]).max()) if n else float("nan")
    return dict(path=path, colour=colour, seed=seed, rec_success=bool(z["success"]), act=act, tcp=tcp, cube=cube,
                cube0=cube0, grasp=grasp, end=end, tcp_err=err)


def analyse(r: dict) -> tuple[dict, list[dict]]:
    act, tcp, cube, grasp = r["act"], r["tcp"], r["cube"], r["grasp"]
    sp = COLOURS.index(r["colour"])
    T = len(act)
    closing = act[:, -1] < 0
    starts = [t for t in range(T) if closing[t] and (t == 0 or not closing[t - 1])]
    closes = []
    for k, t in enumerate(starts):
        d = np.linalg.norm(cube[t, :, :2] - tcp[t, :2], axis=1)
        j = int(d.argmin())
        win = grasp[t:min(T, t + GRASP_WINDOW + 1)]
        got = [i for i in range(3) if win[:, i].any()]
        closes.append(dict(k=k, step=t, nearest=COLOURS[j], nearest_is_special=j == sp,
                           dxy_cm=100 * d[j], dxy_special_cm=100 * d[sp],
                           dz_cm=100 * (tcp[t, 2] - cube[t, j, 2]),
                           yaw_err_deg=float(face_err_deg(closing_dir_yaw(tcp[t, 3:]), quat_yaw(cube[t, j, 3:]))),
                           grasped=COLOURS[got[0]] if got else ""))
    ever = grasp.any(axis=0)
    first_g = [(int(np.argmax(grasp[:, i])), i) for i in range(3) if ever[i]]
    first_cube = COLOURS[min(first_g)[1]] if first_g else ""
    lifted = [(cube[:, i, 2] > 0.06).any() for i in range(3)]
    moved_cm = 100 * np.linalg.norm(cube[-1, :, :2] - r["cube0"][:, :2], axis=1)
    e = r["end"]
    in_left = [c for c in COLOURS if e[f"{c}_in_left"]]
    left = "none" if not in_left else ("right" if in_left == [r["colour"]] else
                                       ("wrong" if r["colour"] not in in_left else "both"))
    sp_end = cube[-1, sp, :2]
    row = dict(file=os.path.basename(r["path"]), seed=r["seed"], colour=r["colour"], success=e["success"],
               rec_success=r["rec_success"], stage_id=e["stage_id"], left=left, steps=T,
               tcp_err_mm=1000 * r["tcp_err"], n_closes=len(starts), first_grasp=first_cube,
               first_grasp_is_special=first_cube == r["colour"],
               special_grasped=bool(ever[sp]), special_lifted=bool(lifted[sp]),
               n_grasped_cubes=int(ever.sum()), n_lifted_cubes=int(sum(lifted)),
               special_moved_cm=float(moved_cm[sp]),
               special_end_to_left_cm=100 * float(np.linalg.norm(sp_end - LEFT_BOX)),
               special_end_z_cm=100 * float(cube[-1, sp, 2]),
               first_close_step=closes[0]["step"] if closes else -1,
               first_close_dxy_special_cm=closes[0]["dxy_special_cm"] if closes else np.nan,
               first_close_nearest_is_special=closes[0]["nearest_is_special"] if closes else False,
               first_close_dz_cm=closes[0]["dz_cm"] if closes else np.nan,
               first_close_yaw_err=closes[0]["yaw_err_deg"] if closes else np.nan,
               first_close_grasped=closes[0]["grasped"] if closes else "")
    return row, closes


def job(path: str):
    try:
        row, closes = analyse(replay(path))
        return row, closes, None
    except Exception as ex:  # one bad episode must not stop the rest
        return None, None, f"{path}: {type(ex).__name__}: {ex}"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cmd_replay(a) -> None:
    for run in a.runs:
        files = sorted(glob.glob(f"{run}/**/episodes/*.npz", recursive=True))[: a.limit]
        model = Path(run).name
        out = Path(a.out) / model
        out.mkdir(parents=True, exist_ok=True)
        rows, closes, errs = [], [], []
        with mp.get_context("spawn").Pool(a.procs) as pool:
            for i, (row, cl, err) in enumerate(pool.imap(job, files, chunksize=2), 1):
                if err:
                    errs.append(err)
                    print("[diag] ERROR", err, flush=True)
                    continue
                rows.append(row)
                closes += [{"file": row["file"], "left": row["left"], "success": row["success"], **c} for c in cl]
                if i % 25 == 0 or i == len(files):
                    print(f"[diag] {model} {i}/{len(files)}", flush=True)
        write_csv(out / "episodes.csv", rows)
        write_csv(out / "closes.csv", closes)
        bad = sum(r["success"] != r["rec_success"] for r in rows)
        print(f"[diag] {model}: {len(rows)} episodes, {len(errs)} errors, replay success differs in {bad}, "
              f"max TCP error {max(r['tcp_err_mm'] for r in rows):.2f} mm", flush=True)


def cmd_summary(a) -> None:
    import pandas as pd
    for d in sorted(Path(a.out).iterdir()):
        if not (d / "episodes.csv").exists():
            continue
        e, c = pd.read_csv(d / "episodes.csv"), pd.read_csv(d / "closes.csv")
        print(f"\n===== {d.name}: {len(e)} episodes, SR {e.success.mean():.3f}; replay matches recorded success in "
              f"{(e.success == e.rec_success).mean():.1%}, TCP error median {e.tcp_err_mm.median():.2f} mm, "
              f"max {e.tcp_err_mm.max():.2f} mm")
        print(pd.crosstab(e.left, e.success, margins=True).to_string())
        n = e[e.left == "none"]
        print(f"\n-- left box empty ({len(n)}): what happened to the cubes")
        cat = np.select(
            [n.n_grasped_cubes == 0, n.first_grasp_is_special & n.special_lifted, n.first_grasp_is_special,
             n.first_grasp != ""],
            ["never grasped any cube", "lifted the right cube, not in left box", "grasped the right cube, never lifted",
             "grasped another cube first"], "other")
        print(pd.Series(cat).value_counts().to_string())
        print("\n-- first close command (left box empty vs successful episodes), median:")
        for name, g in (("left empty", n), ("success", e[e.success])):
            print(f"  {name:<10} near right cube {g.first_close_nearest_is_special.mean():.0%}, "
                  f"xy to right cube {g.first_close_dxy_special_cm.median():.1f} cm, "
                  f"height above cube {g.first_close_dz_cm.median():.1f} cm, "
                  f"yaw err {g.first_close_yaw_err.median():.0f} deg, steps {g.first_close_step.median():.0f}, "
                  f"closes per episode {g.n_closes.median():.0f}")
        c["got"] = c.grasped.fillna("").astype(str) != ""
        f = c[c.k == 0]
        print(f"\n-- first close command, all {len(f)} episodes: before step 50 {(f.step < 50).mean():.0%}, "
              f"grasped {f.got.mean():.0%}, too high (> 2 cm above the cube centre) {(f.dz_cm > 2).mean():.0%}, "
              f"off-centre (> 2 cm in xy) {(f.dxy_cm > 2).mean():.0%}, yaw > 20 deg {(f.yaw_err_deg > 20).mean():.0%}")
        print("\n-- every close command that is near a cube (xy < 4 cm): grasped within 20 steps?")
        near = c[c.dxy_cm < 4]
        for col, bins in (("dxy_cm", [0, 1, 2, 3, 4]), ("yaw_err_deg", [0, 10, 20, 30, 45]),
                          ("dz_cm", [-5, 0, 1, 2, 4, 50])):
            t = near.groupby(pd.cut(near[col], bins, include_lowest=True), observed=True).got.agg(["mean", "size"])
            print(f"  by {col}: " + ", ".join(f"{iv}: {m:.0%} (n={s})" for iv, (m, s) in t.iterrows()))
        low = near[near.dz_cm <= 2]
        for col, bins in (("dxy_cm", [0, 1, 2, 3, 4]), ("yaw_err_deg", [0, 10, 20, 45])):
            t = low.groupby(pd.cut(low[col], bins, include_lowest=True), observed=True).got.agg(["mean", "size"])
            print(f"  at the right height (<= 2 cm), by {col}: "
                  + ", ".join(f"{iv}: {m:.0%} (n={s})" for iv, (m, s) in t.iterrows()))
        miss = near[~near.got]
        why = np.select([miss.dz_cm > 2, miss.dxy_cm > 2, miss.yaw_err_deg > 20],
                        ["too high (> 2 cm)", "off-centre (> 2 cm)", "yaw > 20 deg"], "none of these")
        print(f"  missed ({len(miss)} of {len(near)}), first matching reason: "
              + ", ".join(f"{k} {v}" for k, v in pd.Series(why).value_counts().items()))
        g = n[n.first_grasp_is_special & ~n.special_lifted]
        gc = c[c.file.isin(g.file) & c.got & c.nearest_is_special]
        s = c[c.file.isin(e[e.success].file) & c.got & c.nearest_is_special & (c.k == 0)]
        print(f"  grasping close, median: grasped-right-never-lifted ({len(g)}) dxy {gc.dxy_cm.median():.1f} cm, "
              f"yaw {gc.yaw_err_deg.median():.0f} deg, dz {gc.dz_cm.median():.1f} cm; successful episodes' first "
              f"close dxy {s.dxy_cm.median():.1f} cm, yaw {s.yaw_err_deg.median():.0f} deg, dz {s.dz_cm.median():.1f} cm")
        far = (c.dxy_cm >= 4).mean()
        print(f"  close commands >= 4 cm from every cube: {far:.0%} of {len(c)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="cmd", required=True)
    r = s.add_parser("replay")
    r.add_argument("out")
    r.add_argument("runs", nargs="+")
    r.add_argument("--procs", type=int, default=8)
    r.add_argument("--limit", type=int)
    m = s.add_parser("summary")
    m.add_argument("out")
    a = p.parse_args()
    {"replay": cmd_replay, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
