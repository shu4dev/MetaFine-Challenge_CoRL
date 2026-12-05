"""T3 aim-correction demos (the "D" data): the arm is moved off the push axis at the end of the look pause, and the
planner records a press from there.

    PYTHONPATH=. python cfpo/t3_aim.py states OUT     # OUT/{ctl,rej}/branches.jsonl + states/*.pkl
    python dagger/relabel.py OUT/ctl --keep-gripper --keep-failed \
        --expert cfpo.t3_aim:press_here --expert-kwargs '{"mode": "chosen"}'      (OUT/rej with "rejected")
    python dagger/build_dataset.py segments OUT/ctl OUT/dataset_ctl                 (and rej -> dataset_rej)
    PYTHONPATH=. python cfpo/t3_aim.py pairs OUT      # OUT/pairs.json + pairs.txt

States: one per usable look demo (look/work/look/relabel, training scenes only), the arm moved by inverse kinematics
by delta along the push axis lp, delta sign-balanced over {-16, -12, -8, +8, +12, +16} mm (seeded).
  chosen   = move the TCP back onto the push axis (orientation kept), then the look expert's press.
  rejected = the same press with every target shifted by the current offset (what the policy does: it stays).
A state is kept when chosen succeeds, rejected fails and leaves the other slider alone, the two arms are >= half of
|delta| apart along lp at step 24, and both segments are in the datasets. D trains BC on the chosen chunks only
(PREF_AIM_BC=1); the rejected dataset is still read by look/pref_loss.py.
20 % of the demo seeds are held out of training (held_seeds).

Consolidated from research iterations 019-021 (hover/shift.py, snap/snap.py, aim/see.py, aim/expert.py,
aim/pairs.py); the function bodies are unchanged. The simulator state is used for labels only, never as policy input.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
LOOK = REPO / "look/work/look"
DELTAS_MM = (-16, -12, -8, 8, 12, 16)
GAP = 0.5               # chosen - rejected lp gap at step 24, share of |delta|
HOLD_FRAC = 0.2
RGB_H5 = "trajectory.rgb.pd_joint_delta_pos.physx_cpu.h5"
sys.path.insert(0, str(REPO))


# ---------------------------------------------------------------- geometry and the expert's press
def frame(base):
    """Grasp point and orientation, approach a, the lever (push) vector, lp (lever orthogonal to a), n (+ toward other)."""
    import transforms3d as t3d
    from look.expert import slider_poses
    poses = slider_poses(base)
    tgt = str(base.target_switch)
    p, q = poses[tgt]
    other = poses["blue" if tgt == "red" else "red"][0]
    R = t3d.quaternions.quat2mat(q)
    a, lever = R[:, 2], R[:, 0]
    lp = lever - (lever @ a) * a
    lp /= np.linalg.norm(lp)
    n = np.cross(a, lp)
    n *= np.sign((other - p) @ n) or 1
    return p, q, a, lever, lp, n


def press(planner, base, s, mark):
    """look/expert.py after its pause, every pose moved by s. -1 if the planner cannot plan a segment."""
    import sapien
    from dagger.diagnose import _vec
    from look.expert import LEVER, PRE_GRASP
    p, q, a, lever, _, _ = frame(base)
    mark("close")
    planner.close_gripper(t=6)     # closed before the approach, as the expert closes it at the look pose
    mark("pre")
    pre = sapien.Pose(p + s - a * PRE_GRASP, q)
    if planner.move_to_pose_with_screw(pre) == -1 and planner.move_to_pose_with_RRTConnect(pre) == -1:
        return -1
    mark("descend")
    if planner.move_to_pose_with_screw(sapien.Pose(p + s, q)) == -1:
        return -1
    mark("push")
    if planner.move_to_pose_with_screw(sapien.Pose(p + s + lever * LEVER, q)) == -1:
        return -1
    mark("hold")
    qpos = _vec(base.agent.robot.get_qpos(), 9)
    action = np.zeros(8, dtype=np.float32)
    action[:7], action[7] = qpos[:7], -1.0     # pd_joint_pos: hold the pushed pose, gripper closed, as the expert
    for _ in range(int(getattr(base, "toggle_hold_steps", 20)) + 10):
        planner.env.step(action)
    return 0


def offset(base):
    """(p, q, a, lp, lp offset vector) of the instructed slider's grasp frame and the TCP."""
    from dagger.diagnose import _vec
    p, q, a, lever, lp, n = frame(base)
    tcp = _vec(base.agent.tcp.pose.p, 3)
    return p, q, a, lp, ((tcp - p) @ lp) * lp


def press_here(planner, part_name="button", mode="chosen"):
    """dagger/relabel.py expert: chosen (re-centre, then press) or rejected (press where the arm is)."""
    import sapien
    from dagger.diagnose import _vec
    base = planner.env.unwrapped
    p, q, a, lp, off = offset(base)
    if mode == "chosen":
        tcp = base.agent.tcp.pose
        if planner.move_to_pose_with_screw(sapien.Pose(_vec(tcp.p, 3) - off, _vec(tcp.q, 4))) == -1:
            return -1
        s = np.zeros(3)
    elif mode == "rejected":
        s = off
    else:
        raise ValueError(mode)
    if press(planner, base, s, lambda _: None) == -1:
        return -1
    # relabel.py saves only trajectories whose returned info says success. The rejected press is meant to fail,
    # so both arms report success here and the true outcome is read from the replayed h5 (pairs()).
    return None, None, None, None, {"success": True}


class Snapper:
    """Moves the TCP by a world vector with inverse kinematics (orientation kept), zeroes joint velocities and resets
    the controller targets, so the arm stays where it was put."""

    def __init__(self, base):
        import torch
        self.robot = base.agent.robot
        art = self.robot._objs[0]
        self.pin = art.create_pinocchio_model()
        self.tcp_idx = art.get_links().index(base.agent.tcp._objs[0])
        self.mask = np.array([True] * 7 + [False] * (len(art.get_qpos()) - 7))
        self.torch = torch

    def move(self, base, delta):
        import sapien
        from dagger.diagnose import _vec
        art = self.robot._objs[0]
        q0 = np.asarray(art.get_qpos(), dtype=np.float64)
        tcp = base.agent.tcp.pose
        p0, q_tcp = _vec(tcp.p, 3), _vec(tcp.q, 4)
        target = sapien.Pose(p0 + delta, q_tcp)
        target_base = art.get_root_pose().inv() * target
        q, ok, _ = self.pin.compute_inverse_kinematics(self.tcp_idx, target_base, initial_qpos=q0,
                                                       active_qmask=self.mask, max_iterations=500)
        q = np.asarray(q, dtype=np.float64)
        q[~self.mask] = q0[~self.mask]
        self.robot.set_qpos(self.torch.as_tensor(q[None], dtype=self.torch.float32))
        self.robot.set_qvel(self.torch.zeros((1, len(q)), dtype=self.torch.float32))
        base.agent.controller.reset()
        now = base.agent.tcp.pose
        err_mm = float(np.linalg.norm(_vec(now.p, 3) - (p0 + delta)) * 1000)
        dq = abs(float(np.dot(_vec(now.q, 4), q_tcp)))
        err_deg = float(np.degrees(2 * np.arccos(min(1.0, dq))))
        return bool(ok), err_mm, err_deg


# ---------------------------------------------------------------- states and pairs
def held_seeds(seeds):
    """The 20 % of demo seeds held out of training."""
    s = sorted(set(int(x) for x in seeds))
    perm = np.random.default_rng(0).permutation(s)
    return set(int(x) for x in perm[:round(HOLD_FRAC * len(s))])


def end_of_pause(actions):
    """The diverge frame of a planner (pd_joint_pos) look demo: the arm leaves the look pose."""
    from look.contrast_mask import diverge_frames
    delta = np.concatenate([np.diff(actions[:, :7], axis=0, prepend=actions[:1, :7]), actions[:, 7:8]], 1)
    return diverge_frames(delta, 0.01)[1]


def deltas_for(n, seed=0):
    """A sign-balanced, seeded delta per state."""
    reps = np.resize(np.array(DELTAS_MM), n)
    return [int(x) for x in np.random.default_rng(seed).permutation(reps)]


def states(out, smoke=False):
    import h5py
    from dagger.diagnose import _vec
    from eval.eval_toggle_switch import _make_env, _variant_extra
    from look.cf_branches import state_at
    from utils.eval_common import build_base_env_kwargs, load_task_config
    cfg = load_task_config(REPO / "eval/configs/toggle_switch_table.yaml")
    envs = {c: _make_env(build_base_env_kwargs(cfg, extra=_variant_extra(cfg, c))) for c in ("red", "blue")}
    snappers = {c: Snapper(e.unwrapped) for c, e in envs.items()}
    dirs = [d for d in sorted((LOOK / "relabel").iterdir()) if json.loads((d / "status.json").read_text())["replay_ok"]]
    dirs = dirs[:4] if smoke else dirs
    rows = {"ctl": [], "rej": []}
    for arm in rows:
        (out / arm / "states").mkdir(parents=True, exist_ok=True)
    deltas = deltas_for(len(dirs))
    try:
        for d, mm in zip(dirs, deltas):
            st = json.loads((d / "status.json").read_text())
            seed, colour = int(st["seed"]), st["colour"]
            with h5py.File(d / "trajectory.h5") as f:
                try:
                    t = end_of_pause(f["traj_0/actions"][:])
                except ValueError:
                    continue
                state = state_at(f, t)
            env = envs[colour]
            base = env.unwrapped
            env.reset(seed=seed)
            base.set_state_dict(state)
            p, q, a, lever, lp, n = frame(base)
            q0 = np.asarray(base.agent.robot.get_qpos().cpu()).reshape(-1)
            ok, e_mm, e_deg = snappers[colour].move(base, lp * mm / 1000)
            if not ok or e_mm > 1.0:
                print(f"[aim] {d.name}: IK failed ({e_mm:.2f} mm)", flush=True)
                continue
            moved = base.get_state_dict()
            q1 = np.asarray(base.agent.robot.get_qpos().cpu()).reshape(-1)
            tcp = _vec(base.agent.tcp.pose.p, 3)
            sc = pickle.loads((LOOK / "states" / f"{d.name}.pkl").read_bytes())["scene"]
            name = f"{colour}_{seed}_t{t:03d}"
            row = {"name": name, "seed": seed, "colour": colour, "t": t, "reason": "aim", "demo": d.name,
                   "delta_mm": mm, "lp_mm": float((tcp - p) @ lp * 1000), "dq": float(np.abs(q1 - q0)[:7].max()),
                   "p": p.tolist(), "lp": lp.tolist()}
            for arm in rows:
                with open(out / arm / "states" / f"{name}.pkl", "wb") as g:
                    pickle.dump({"state": moved, "scene": sc and dict(sc, colour=colour), "seed": seed,
                                 "colour": colour, "t": t, "qpos": q1}, g, protocol=pickle.HIGHEST_PROTOCOL)
                rows[arm].append(row)
            print(f"[aim] {name} delta {mm:+d} mm, lp {row['lp_mm']:+.1f} mm, dq {row['dq']:.3f}", flush=True)
    finally:
        for e in envs.values():
            e.close()
    for arm, r in rows.items():
        (out / arm / "branches.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r))
    print(f"[aim] {len(rows['ctl'])} states from {len(dirs)} demos")


def outcome(seg_dir, row):
    """Success (with the gate) anywhere in the replay, and the TCP's lp offset (mm) at step 24 (or the last)."""
    import h5py
    with h5py.File(seg_dir / RGB_H5) as f:
        succ = bool(np.asarray(f["traj_0/success"][:]).any())
        tcp = np.asarray(f["traj_0/obs/extra/tcp_pose"][:, :3])
    lp_24 = float((tcp[min(24, len(tcp) - 1)] - np.array(row["p"])) @ np.array(row["lp"]) * 1000)
    return succ, lp_24


def pairs(root):
    import pandas as pd
    rows = [json.loads(x) for x in (root / "ctl" / "branches.jsonl").read_text().splitlines() if x]
    held = held_seeds([r["seed"] for r in rows])
    tabs = {}
    for arm in ("ctl", "rej"):
        t = pd.concat([pd.read_parquet(f) for f in sorted((root / f"dataset_{arm}" / "data").rglob("*.parquet"))])
        first = t[t.frame_index == 0]
        tabs[arm] = {tuple(np.round(np.asarray(r["observation.state"], np.float64), 5)): int(r["index"])
                     for _, r in first.iterrows()}
    count = {k: 0 for k in ("states", "no_status", "chosen_fail", "rejected_ok", "other", "gap", "no_segment", "kept")}
    rec, by_sign = {"aim_train": [], "aim_held": []}, {"+": 0, "-": 0}
    for r in rows:
        count["states"] += 1
        segs = {arm: root / arm / "relabel" / r["name"] for arm in ("ctl", "rej")}
        st = {arm: json.loads((s / "status.json").read_text()) if (s / "status.json").exists() else None
              for arm, s in segs.items()}
        if not all(x and x.get("replay_ok") for x in st.values()):
            count["no_status"] += 1
            continue
        (cs, c24), (rs, r24) = outcome(segs["ctl"], r), outcome(segs["rej"], r)
        if not cs:
            count["chosen_fail"] += 1
            continue
        if rs:
            count["rejected_ok"] += 1
            continue
        if st["rej"].get("other_toggled") or st["ctl"].get("other_toggled"):
            count["other"] += 1
            continue
        if abs(r24 - c24) < GAP * abs(r["delta_mm"]):
            count["gap"] += 1
            continue
        key = tuple(np.round(np.asarray(pickle.loads((root / "ctl" / "states" / f"{r['name']}.pkl").read_bytes())
                                        ["qpos"], np.float64)[:9], 5))
        idx = {arm: next((i for k, i in tabs[arm].items() if np.allclose(k[:9], key, atol=1e-4)), None)
               for arm in tabs}
        if None in idx.values():
            count["no_segment"] += 1
            continue
        count["kept"] += 1
        by_sign["+" if r["delta_mm"] > 0 else "-"] += 1
        rec["aim_held" if r["seed"] in held else "aim_train"].append(
            [idx["ctl"], idx["rej"], r["seed"], r["colour"], r["delta_mm"]])
    (root / "pairs.json").write_text(json.dumps(rec) + "\n")
    txt = f"counts {count}\nkept by sign {by_sign}\ntrain {len(rec['aim_train'])} held {len(rec['aim_held'])}\n"
    (root / "pairs.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "states":
        states(out, "--smoke" in sys.argv)
    elif cmd == "pairs":
        pairs(out)
    else:
        sys.exit(__doc__)
