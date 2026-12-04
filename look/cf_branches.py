#!/usr/bin/env python3
"""Counterfactual expert relabeling (research iter-001, candidate C1): branch states for dagger/relabel.py.

From every usable look demo (look/work/look/relabel/*, look/expert.py) take two mid-approach states, at 1/3 and 2/3
of the way from the diverge frame (the arm leaves the look pose, look/contrast_mask.py rule) to the first frame in
which a slider moves. Write them twice:

    <out>/cf/   the branch labelled with the OTHER colour (the expert turns to the other slider)
    <out>/ctl/  the same branch labelled with the demo's OWN colour (the control)

Each is a dagger/relabel.py input dir (branches.jsonl + states/<colour>_<seed>_t<step>.pkl). The colour in the name
is the instruction of the segment (dagger/build_dataset.py reads it from there). The scene is the same for both
colours: the slider colours depend only on the seed (core/scene.py _recolor_sliders).

    python look/cf_branches.py make  look/work/look research/work/cf
    python dagger/relabel.py research/work/cf/cf  --keep-gripper     (and .../ctl)
    python look/cf_branches.py keep  research/work/cf     # -> cf_kept/, ctl_kept/: states where BOTH arms succeeded
    python look/cf_branches.py stats research/work/cf     # S0 numbers of the iter-001 pre-registration

S0 kill rule (iter-001, verbatim): kill if fewer than 70 % of branch states give a successful segment in both arms,
or if the CF and own-colour 50-step expert chunks differ (max |d arm action| > 0.05) in fewer than 50 % of them.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from look.contrast_mask import diverge_frames  # noqa: E402

PANDA, OBJ = "panda_wristcam", "100920_object"
QPOS_ARM = slice(13, 20)   # articulation state = pose 7, vel 6, qpos, qvel
QPOS_OBJ = slice(13, 15)
OTHER = {"red": "blue", "blue": "red"}


def branch_frames(actions: np.ndarray, obj_qpos: np.ndarray, thr: float = 0.01) -> tuple[int, int]:
    """Frames 1/3 and 2/3 from the diverge frame to the first slider motion, from a planner (pd_joint_pos) demo."""
    delta = np.concatenate([np.diff(actions[:, :7], axis=0, prepend=actions[:1, :7]), actions[:, 7:8]], 1)
    _, d = diverge_frames(delta, thr)
    moved = np.flatnonzero(np.abs(obj_qpos - obj_qpos[0]).max(1) > 1e-3)
    if not len(moved) or moved[0] <= d + 2:
        raise ValueError("no slider motion after the diverge frame")
    m = int(moved[0])
    return d + round((m - d) / 3), d + round(2 * (m - d) / 3)


def state_at(f: h5py.File, t: int) -> dict:
    es = f["traj_0/env_states"]
    return {g: {k: es[g][k][t:t + 1].copy() for k in es[g]} for g in ("actors", "articulations")}


def make(look: Path, out: Path) -> None:
    rows = {"cf": [], "ctl": []}
    skipped = 0
    for arm in rows:
        (out / arm / "states").mkdir(parents=True, exist_ok=True)
    for d in sorted((look / "relabel").iterdir()):
        st = json.loads((d / "status.json").read_text())
        if not st["replay_ok"]:
            continue
        with h5py.File(d / "trajectory.h5") as f:
            arts = f["traj_0/env_states/articulations"]
            try:
                ts = branch_frames(f["traj_0/actions"][:], arts[OBJ][:, QPOS_OBJ])
            except ValueError:
                skipped += 1
                continue
            states = {t: state_at(f, t) for t in ts}
            qpos = {t: arts[PANDA][t, 13:22].copy() for t in ts}
        scene = pickle.loads((look / "states" / f"{d.name}.pkl").read_bytes())["scene"]
        own = st["colour"]
        for arm, colour in (("cf", OTHER[own]), ("ctl", own)):
            sc = None
            if scene is not None:  # pixel points of the instructed / other slider (dagger/hints.py scene record)
                sc = dict(scene, colour=colour)
                if colour != own:
                    sc["target"], sc["other"] = scene["other"], scene["target"]
            for k, t in enumerate(ts):
                name = f"{colour}_{st['seed']}_t{t:03d}"
                with open(out / arm / "states" / f"{name}.pkl", "wb") as g:
                    pickle.dump({"state": states[t], "scene": sc, "seed": st["seed"], "colour": colour, "t": t,
                                 "qpos": qpos[t]}, g, protocol=pickle.HIGHEST_PROTOCOL)
                rows[arm].append({"name": name, "seed": st["seed"], "colour": colour, "t": t,
                                  "reason": f"approach{k + 1}", "demo": d.name})
    for arm, r in rows.items():
        (out / arm / "branches.jsonl").write_text("".join(json.dumps(x) + "\n" for x in r))
    print(f"[cf] {len(rows['cf'])} branch states per arm from {len(rows['cf']) // 2} demos ({skipped} demos skipped)")


def _status(arm_dir: Path) -> dict[str, dict]:
    rows = [json.loads(x) for x in (arm_dir / "branches.jsonl").read_text().splitlines() if x]
    missing = [r["name"] for r in rows if not (arm_dir / "relabel" / r["name"] / "status.json").exists()]
    if missing:  # an unfinished relabel would read as failures (and fire the S0 kill)
        raise SystemExit(f"{arm_dir}: {len(missing)} of {len(rows)} branches not relabelled yet")
    return {r["demo"] + f"@{r['t']}": {**r, **json.loads((arm_dir / "relabel" / r["name"] / "status.json").read_text())}
            for r in rows}


def _usable(s: dict) -> bool:  # the same filter as dagger/build_dataset.py segments
    return bool(s["replay_ok"]) and not s.get("other_toggled") and (s.get("start_qpos_err") or 0) <= 1e-3


def keep(out: Path) -> None:
    cf, ctl = _status(out / "cf"), _status(out / "ctl")
    both = sorted(k for k in cf if _usable(cf[k]) and _usable(ctl.get(k, {"replay_ok": False})))
    for arm, st in (("cf", cf), ("ctl", ctl)):
        k_dir = out / f"{arm}_kept"
        (k_dir / "relabel").mkdir(parents=True, exist_ok=True)
        (k_dir / "states").mkdir(exist_ok=True)
        for k in both:
            n = st[k]["name"]
            for src, dst in ((out / arm / "relabel" / n, k_dir / "relabel" / n),
                             (out / arm / "states" / f"{n}.pkl", k_dir / "states" / f"{n}.pkl")):
                if not dst.exists():
                    dst.symlink_to(src.resolve())
        (k_dir / "branches.jsonl").write_text("".join(json.dumps(st[k]) + "\n" for k in both))
    print(f"[cf] kept {len(both)} of {len(cf)} branch states (usable in both arms)")


def stats(out: Path, diff_thr: float = 0.05, chunk: int = 50) -> dict:
    cf, ctl = _status(out / "cf"), _status(out / "ctl")
    both = [k for k in cf if _usable(cf[k]) and _usable(ctl.get(k, {"replay_ok": False}))]
    differ = []
    for k in both:
        acts = []
        for arm, st in (("cf", cf), ("ctl", ctl)):
            with h5py.File(out / arm / "relabel" / st[k]["name"] / "trajectory.h5") as f:
                acts.append(f["traj_0/actions"][:chunk, :7])
        n = min(len(a) for a in acts)
        differ.append(float(np.abs(acts[0][:n] - acts[1][:n]).max()) > diff_thr)
    res = {"branch_states": len(cf), "usable_both": len(both), "usable_share": len(both) / max(len(cf), 1),
           "usable_cf": sum(_usable(s) for s in cf.values()), "usable_ctl": sum(_usable(s) for s in ctl.values()),
           "differ_share": float(np.mean(differ)) if differ else 0.0,
           "frames_cf": sum(cf[k]["frames"] for k in both), "frames_ctl": sum(ctl[k]["frames"] for k in both),
           "by_reason": {r: sum(cf[k]["reason"] == r for k in both) for r in ("approach1", "approach2")},
           "cf_fail_errors": sorted({(s.get("error") or "")[:60] for s in cf.values() if not _usable(s)})[:10]}
    res["kill"] = res["usable_share"] < 0.70 or res["differ_share"] < 0.50
    (out / "s0_stats.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    return res


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["make", "keep", "stats"])
    p.add_argument("dirs", type=Path, nargs="+", help="make: LOOK_DIR OUT_DIR; keep / stats: OUT_DIR")
    a = p.parse_args()
    if a.cmd == "make":
        make(*a.dirs)
    elif a.cmd == "keep":
        keep(a.dirs[0])
    else:
        stats(a.dirs[0])


if __name__ == "__main__":
    main()
