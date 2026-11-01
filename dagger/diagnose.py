#!/usr/bin/env python3
"""Diagnosis of the T3 arms: where unsuccessful episodes stop, what the expert labels do, data stats.

  geometry  both slider grasp poses of every dev scene (simulator once; SAPIEN needs a visible GPU even
            without rendering, it segfaults on CPU only)
      python dagger/diagnose.py geometry [--seeds eval/seeds/dev/toggle_switch_table_100.json] --out geo.json
  episodes  every Understanding episode of the given tools/run_eval.py runs: distances to both sliders over
            time, where the TCP ends relative to the planner's pre-grasp pose, stall, gripper; per run a table
            of outcomes and of what the "none" episodes did; --ref NAME adds outcome transitions REF -> run
      python dagger/diagnose.py episodes b0=<run dir> t3_df_r1=<run dir> ... --geometry geo.json [--out DIR]
  segments  every relabelled expert segment of the given branch dirs (dagger/relabel.py): start distance to
            the target, how far the expert first moves AWAY from it, gripper re-opening, still frames
      python dagger/diagnose.py segments d_r1=dagger/work/d/r1 df_r1=dagger/work/df/r1 ... [--out DIR]
  collect   per branch dir: rollout outcomes, branches by reason, planner / replay success, dataset size
      python dagger/diagnose.py collect d_r1=dagger/work/d/r1 ...

bash dagger/run.sh diag runs all four on every registered evaluation and branch dir ($WORK/diag/).

Geometry: get_grasp_pose_from_config(.., "button", grasp_id) as in dagger/rollout.py and core/skill.py;
the planner's pre-grasp point is 4 cm back along the grasp pose's z axis (core/skill.py toggle_switch).
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

COLOURS = ("red", "blue")
PRE_GRASP = 0.04          # m, core/skill.py toggle_switch pre_grasp_distance
STILL = 0.02              # |delta joint action| below this on all 7 arm joints = a still frame
RGB_H5 = "trajectory.rgb.pd_joint_delta_pos.physx_cpu.h5"
ORIG = REPO / "demos/CoRL/toggle_switch_table/mixed/lerobot"


def other(c: str) -> str:
    return "blue" if c == "red" else "red"


def _vec(x, n: int) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)[:n]


def named(args: list[str]) -> dict[str, Path]:
    out = {}
    for a in args:
        name, _, path = a.partition("=")
        if not path:
            raise SystemExit(f"expected name=path, got {a!r}")
        out[name] = Path(path)
    return out


# --------------------------------------------------------------------------- geometry

def geometry(seeds_file: Path, out: Path) -> None:
    import transforms3d as t3d

    from eval.eval_toggle_switch import _make_env, _variant_extra
    from utils.eval_common import build_base_env_kwargs, load_task_config
    from utils.grasp_compute import get_grasp_pose_from_config

    seeds = json.loads(seeds_file.read_text())
    seeds = [int(s) for s in (seeds["seeds"] if isinstance(seeds, dict) else seeds)]
    cfg = load_task_config(REPO / "eval/configs/toggle_switch_table.yaml")
    kw = build_base_env_kwargs(cfg, extra=_variant_extra(cfg, "red"))
    kw["obs_mode"] = "none"   # same scene, no rendering
    env = _make_env(kw)
    base = env.unwrapped
    geo = {}
    try:
        for s in seeds:
            env.reset(seed=s)
            g = {}
            for c in COLOURS:
                gid = base._LINK_TO_JOINT_ID[base.scene_builder.switch_color[c]]
                pose = get_grasp_pose_from_config(base, "button", grasp_id=int(gid))
                R = t3d.quaternions.quat2mat(_vec(pose.q, 4))
                g[c] = {"p": _vec(pose.p, 3).tolist(), "approach": R[:, 2].tolist(), "lever": R[:, 0].tolist()}
            geo[str(s)] = g
    finally:
        env.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"seeds_file": str(seeds_file), "scenes": geo}) + "\n")
    print(f"[geometry] {len(geo)} scenes -> {out}")


# --------------------------------------------------------------------------- episodes

def episode_row(run: str, r, z, g: dict) -> dict:
    tcp = z["tcp_pose"][:, :3].astype(np.float64)
    q = z["qpos"].astype(np.float64)
    a = z["action"].astype(np.float64)
    c = r.variant
    pt, po = np.array(g[c]["p"]), np.array(g[other(c)]["p"])
    ap, lv = np.array(g[c]["approach"]), np.array(g[c]["lever"])
    across = np.cross(ap, lv)
    dt = np.linalg.norm(tcp - pt, axis=1) * 100
    do = np.linalg.norm(tcp - po, axis=1) * 100
    rel = tcp[-1] - pt
    depth = float(rel @ ap) * 100                    # -4 at the pre-grasp point, 0 at the grasp point
    tail = slice(-min(100, len(tcp)), None)
    width = q[:, 7] + q[:, 8]
    near = np.flatnonzero(np.minimum(dt, do) < 5)
    return {"run": run, "seed": int(r.seed), "colour": c, "outcome": r.outcome, "success": bool(r.success),
            "length": int(r.episode_length), "min_target_cm": dt.min(), "min_other_cm": do.min(),
            "end_target_cm": dt[-1], "end_other_cm": do[-1],
            "end_depth_cm": depth, "end_lateral_cm": float(np.linalg.norm(rel - (rel @ ap) * ap)) * 100,
            "end_lever_cm": float(rel @ lv) * 100, "end_across_cm": float(rel @ across) * 100,
            "other_across_cm": float((po - pt) @ across) * 100, "other_lever_cm": float((po - pt) @ lv) * 100,
            "end_pregrasp_cm": float(np.linalg.norm(tcp[-1] - (pt - PRE_GRASP * ap))) * 100,
            "tail_move_cm": float(np.linalg.norm(tcp[tail].max(0) - tcp[tail].min(0))) * 100,
            "tail_width_cm": float(width[tail].mean()) * 100,
            "tail_still_share": float((np.abs(a[tail, :7]).max(1) < STILL).mean()) if len(a) else np.nan,
            "first_within_5cm": int(near[0]) if near.size else -1}


def none_kind(r) -> str:
    """What an episode that toggled nothing did."""
    if r.min_target_cm < 1.5:
        return "touched target"
    if r.min_other_cm < 1.5:
        return "touched other"
    if r.tail_move_cm < 1.0:
        return "stalled at pre-grasp" if r.end_pregrasp_cm < 1.5 else "stalled elsewhere"
    return "still moving"


def episodes(runs: dict[str, Path], geo_file: Path, out: Path | None, ref: str | None) -> None:
    import pandas as pd

    from dagger.analyze import load

    geo = json.loads(geo_file.read_text())["scenes"]
    rows = []
    for name, run in runs.items():
        e = load(run).reset_index()
        missing = sorted({str(s) for s in e.seed} - set(geo))
        if missing:
            raise SystemExit(f"{name}: no geometry for seeds {missing[:5]}...; rerun geometry with its seeds file")
        for r in e.itertuples():
            rows.append(episode_row(name, r, np.load(run / r.traj_file), geo[str(r.seed)]))
    d = pd.DataFrame(rows)
    d["kind"] = ""
    nn = d.outcome == "none"
    if nn.any():
        d.loc[nn, "kind"] = d[nn].apply(none_kind, axis=1)
    d["toggled_no_success"] = d.outcome.isin(["right", "both"]) & ~d.success
    pd.set_option("display.width", 220, "display.max_columns", 30)
    order = list(runs)

    t = d.groupby("run").agg(n=("seed", "size"), SR=("success", "mean"),
                             toggled_no_success=("toggled_no_success", "sum")).reindex(order)
    t = t.join(d.pivot_table(index="run", columns="outcome", values="seed", aggfunc="size", fill_value=0)
               .reindex(columns=["right", "wrong", "both", "none"], fill_value=0))
    print("== outcomes (toggled_no_success: target moved but the contact/hold condition failed)")
    print(t.round(3).to_string())
    print("\n== what the 'none' episodes did (touched: TCP within 1.5 cm; stalled: moved < 1 cm in the last "
          "100 steps; at pre-grasp: within 1.5 cm of the planner's pre-grasp point)")
    print(d[nn].pivot_table(index="run", columns="kind", values="seed", aggfunc="size", fill_value=0)
          .reindex(order).fillna(0).astype(int).to_string())
    print("\n== 'none' episodes, medians. End position relative to the target grasp point: depth along the "
          "approach axis (-4 = pre-grasp, 0 = grasp point), lever = along the push direction (the planner pushes "
          "+2.2), across = sideways (the other slider is at other_across)")
    cols = ["min_target_cm", "end_target_cm", "end_depth_cm", "end_lever_cm", "end_across_cm", "other_across_cm",
            "end_pregrasp_cm", "tail_move_cm", "tail_width_cm", "tail_still_share"]
    print(d[nn].groupby("run")[cols].median().reindex(order).round(2).to_string())
    print("\n== same for episodes that toggled the target and succeeded (where a good press ends)")
    print(d[d.success & (d.outcome == "right")].groupby("run")[cols[:7]].median().reindex(order).round(2).to_string())
    if ref:
        if ref not in runs:
            raise SystemExit(f"--ref {ref} is not one of the runs")
        base = d[d.run == ref].set_index(["seed", "colour"]).outcome
        for name in order:
            if name == ref:
                continue
            x = d[d.run == name].set_index(["seed", "colour"]).outcome.reindex(base.index)
            print(f"\n== outcome {ref} (rows) -> {name} (columns), same scene and instruction")
            print(pd.crosstab(base, x).to_string())
    if out:
        out.mkdir(parents=True, exist_ok=True)
        d.to_csv(out / "episodes.csv", index=False)
        print(f"\n[episodes] {len(d)} episodes -> {out / 'episodes.csv'}")


# --------------------------------------------------------------------------- segments

def segment_rows(name: str, bdir: Path) -> list[dict]:
    import h5py

    rel = bdir / "relabel"
    if not rel.is_dir():
        return []
    stats = [json.loads((x / "status.json").read_text()) for x in sorted(rel.iterdir()) if (x / "status.json").exists()]
    rows, rec, cur = [], None, None
    for s in sorted(stats, key=lambda s: (s["colour"], s["seed"], s["t"])):
        h5 = rel / s["name"] / RGB_H5
        if not (s.get("replay_ok") and h5.exists()):
            continue
        key = (s["colour"], s["seed"])
        if key != cur:  # rollout pkls are large: load each once
            path = bdir / "rollouts" / f"{s['colour']}_{s['seed']}.pkl"
            rec, cur = (pickle.loads(path.read_bytes()) if path.exists() else None), key
        if rec is None:
            continue
        with h5py.File(h5) as f:
            tcp = f["traj_0/obs/extra/tcp_pose"][:, :3].astype(np.float64)
            q = f["traj_0/obs/agent/qpos"][:].astype(np.float64)
            a = f["traj_0/actions"][:].astype(np.float64)
        dist = np.linalg.norm(tcp - _vec(rec["points"][s["colour"]], 3), axis=1) * 100
        t_min = int(dist.argmin())
        width = (q[:, 7] + q[:, 8]) * 100
        rows.append({"set": name, "name": s["name"], "reason": s["reason"], "kept_closed": bool(s.get("kept_closed")),
                     "frames": len(a), "start_cm": dist[0], "closest_cm": dist[t_min],
                     "retreat_cm": float(dist[: t_min + 1].max() - dist[0]),
                     "start_width_cm": width[0], "reopen_cm": float(width[:20].max() - width[0]),
                     "still_share": float((np.abs(a[:, :7]).max(1) < STILL).mean()),
                     "other_toggled": bool(s.get("other_toggled"))})
    return rows


def orig_still_share() -> float | None:
    import pandas as pd

    files = sorted((ORIG / "data").glob("*/*.parquet"))
    if not files:
        return None
    acts = np.stack(pd.concat([pd.read_parquet(f, columns=["action"]) for f in files]).action.to_numpy())
    return float((np.abs(acts[:, :7]).max(1) < STILL).mean())


def segments(dirs: dict[str, Path], out: Path | None) -> None:
    import pandas as pd

    d = pd.DataFrame([r for name, b in dirs.items() for r in segment_rows(name, b)])
    if d.empty:
        raise SystemExit("no replayed segments found")
    d["retreats"] = d.retreat_cm > 1.0
    d["reopens"] = d.reopen_cm > 2.0
    pd.set_option("display.width", 220, "display.max_columns", 30)
    agg = dict(n=("name", "size"), start_cm=("start_cm", "median"), retreats=("retreats", "mean"),
               retreat_cm=("retreat_cm", "median"), reopens=("reopens", "mean"), kept_closed=("kept_closed", "mean"),
               still=("still_share", "mean"), frames=("frames", "median"), other_toggled=("other_toggled", "sum"))
    print("== expert segments (retreats: moves > 1 cm away from the target before its closest approach; "
          "reopens: gripper opens > 2 cm in the first 20 frames; still: share of frames with all arm "
          f"joint actions < {STILL})")
    print(d.groupby("set").agg(**agg).reindex(list(dirs)).round(3).to_string())
    print("\n== by branch reason")
    print(d.groupby(["set", "reason"]).agg(**agg).round(3).to_string())
    near = d[d.start_cm < 4.0]
    if len(near):
        print("\n== segments starting within 4 cm of the target (closer than the pre-grasp point)")
        print(near.groupby("set").agg(**agg).reindex([k for k in dirs if k in set(near.set)]).round(3).to_string())
    ref = orig_still_share()
    if ref is not None:
        print(f"\noriginal demos: still share {ref:.3f}")
    if out:
        out.mkdir(parents=True, exist_ok=True)
        d.to_csv(out / "segments.csv", index=False)
        print(f"[segments] {len(d)} segments -> {out / 'segments.csv'}")


# --------------------------------------------------------------------------- collect

def collect(dirs: dict[str, Path]) -> None:
    import pandas as pd

    rows = []
    for name, b in dirs.items():
        r = {"set": name}
        rc = b / "rollouts" / "rollouts.csv"
        if rc.exists():
            ro = pd.read_csv(rc)
            r["episodes"] = len(ro)
            r["rollout_SR"] = round(ro.success.mean(), 3)
            r.update({f"r_{k}": int((ro.outcome == k).sum()) for k in ("right", "wrong", "both", "none")})
        bj = b / "branches.jsonl"
        if bj.exists():
            reasons = Counter(json.loads(x)["reason"] for x in bj.read_text().splitlines() if x)
            r.update({f"br_{k}": v for k, v in sorted(reasons.items())})
        st = [json.loads(x.read_text()) for x in (b / "relabel").glob("*/status.json")] if (b / "relabel").is_dir() else []
        if st:
            r["labels"] = len(st)
            r["planner_ok"] = round(np.mean([s["planner_ok"] for s in st]), 3)
            r["replay_ok"] = round(np.mean([s["replay_ok"] for s in st]), 3)
            r["kept_closed"] = sum(bool(s.get("kept_closed")) for s in st)
            r["other_toggled"] = sum(bool(s.get("other_toggled")) for s in st)
        for part in ("segments", "dataset"):
            info = b / part / "meta/info.json"
            if info.exists():
                m = json.loads(info.read_text())
                r[f"{part}_eps"], r[f"{part}_frames"] = m["total_episodes"], m["total_frames"]
        tb = b / "dataset" / "t3_build.json"
        src = json.loads(tb.read_text())["stats_from"] if tb.exists() else "aggregate"
        r["stats"] = "original demos" if src != "aggregate" and Path(src).resolve() == ORIG.resolve() else src
        rows.append(r)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(pd.DataFrame(rows).set_index("set").fillna("").to_string())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("geometry")
    a.add_argument("--seeds", type=Path, default=REPO / "eval/seeds/dev/toggle_switch_table_100.json")
    a.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("episodes")
    a.add_argument("runs", nargs="+", help="name=<tools/run_eval.py run dir>")
    a.add_argument("--geometry", type=Path, required=True)
    a.add_argument("--ref", default=None, help="run name for outcome transitions")
    a.add_argument("--out", type=Path, default=None)
    a = sub.add_parser("segments")
    a.add_argument("dirs", nargs="+", help="name=<branches dir with relabel/>")
    a.add_argument("--out", type=Path, default=None)
    a = sub.add_parser("collect")
    a.add_argument("dirs", nargs="+", help="name=<branches dir>")
    args = p.parse_args()

    if args.cmd == "geometry":
        geometry(args.seeds, args.out)
    elif args.cmd == "episodes":
        episodes(named(args.runs), args.geometry, args.out, args.ref)
    elif args.cmd == "segments":
        segments(named(args.dirs), args.out)
    else:
        collect(named(args.dirs))


if __name__ == "__main__":
    main()
