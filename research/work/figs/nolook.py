"""Smoothness of the whole motion, without the deliberate look pause (user's rule, 2026-12-06).

Rule: every movement of the episode is scored, from the start-up (first TCP speed > 20% of the peak) to the last
movement (last speed > 5% of the peak). A stop (>= 3 steps under 5% of the peak) is removed only if it is
deliberate, i.e. the demonstrations make it too: the look pause of the Task 3 look demonstrations (one stop of
~30 steps). For models trained on look demos we remove the longest stop of >= 10 steps; every other stop stays in
and is scored. Baselines (no look demos) and Task 1 (no deliberate stop in its demos) keep everything.

Metrics per episode: LDLJ of the TCP path per moving segment (mean over segments), SPARC likewise, and the action
roughness mean |d2 a| over the kept steps. Paired as compare.py (units both solved, Wilcoxon, scene bootstrap).

    PYTHONPATH=. python research/work/figs/nolook.py t3|t1
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from final_study.analysis import _nanmean, _path_metrics, load_run, paired_motion

STOP_V, START_V, MIN_RUN, LOOK_MIN = 0.05, 0.2, 3, 10
OUT = Path("research/work/figs")


def _runs(mask):
    out, s = [], None
    for i, x in enumerate(list(mask) + [False]):
        if x and s is None:
            s = i
        elif not x and s is not None:
            out.append((s, i))
            s = None
    return out


def metrics(npz, look: bool):
    z = np.load(npz)
    a, pos, dt = z["action"].astype(np.float64)[:, :7], z["tcp_pose"][:, :3].astype(np.float64), float(z["dt"])
    n = min(len(a), len(pos))
    a, pos = a[:n], pos[:n]
    if n < 8:
        return {}
    v = np.linalg.norm(np.diff(pos, axis=0), axis=1) / dt
    peak = v.max()
    if peak <= 0:
        return {}
    start = int(np.argmax(v > START_V * peak))
    end = int(np.flatnonzero(v > STOP_V * peak)[-1]) + 1
    stops = [(s + start, e + start) for s, e in _runs(v[start:end] < STOP_V * peak) if e - s >= MIN_RUN]
    drop = []
    if look and stops:
        s, e = max(stops, key=lambda x: x[1] - x[0])
        if e - s >= LOOK_MIN:
            drop = [(s, e)]
    keep = np.zeros(len(v), bool)
    keep[start:end] = True
    for s, e in drop:
        keep[s:e] = False
    segs = [(s, e + 1) for s, e in _runs(keep)]
    pm = [_path_metrics(pos[s:e], dt) for s, e in segs]
    rough = [np.abs(np.diff(a[s:e], 2, axis=0)).sum() for s, e in segs if e - s >= 3]
    nr = sum(max(e - s - 2, 0) for s, e in segs)
    return {"ldlj_nolook": _nanmean([x[0] for x in pm]), "sparc_nolook": _nanmean([x[1] for x in pm]),
            "rough_nolook": (sum(rough) / (nr * 7)) if nr else np.nan,
            "look_s": sum(e - s for s, e in drop) * dt, "time_moving_s": keep.sum() * dt}


def load(paths, look):
    out = []
    for d in paths:
        d = Path(d)
        e = load_run(d, with_motion=True).reset_index(drop=True)
        raw = pd.read_csv(d / "episodes.csv")
        raw = raw[raw.protocol == "understanding"] if "protocol" in raw else raw
        extra = pd.DataFrame([metrics(d / f, look) for f in raw.traj_file])
        out.append(pd.concat([e, extra], axis=1))
    return pd.concat(out, ignore_index=True)


def tsv(path):
    return dict(x.split("\t")[:2] for x in Path(path).read_text().splitlines() if x.strip())


def main(task):
    if task == "t3":
        r = tsv("dagger/work/runs.tsv")
        models = {"B0-T3": ([r[f"b0@test4{s}"] for s in ("", "@s1", "@s2")], False),
                  "D-T3": ([r[f"t3_c38@test4{s}"] for s in ("", "@s1", "@s2")], True)}
        f = OUT / "runs.tsv"
        if f.exists():
            dh = [p for k, p in tsv(f).items() if k.startswith("dh_t3@test4") and p]
            if dh:
                models["DH-T3"] = (dh, True)
        refs = [("DH-T3", "D-T3"), ("DH-T3", "B0-T3"), ("D-T3", "B0-T3")]
    else:
        a, b = tsv("research/work/t1/aim/runs.tsv"), tsv("research/work/dh_t1/runs.tsv")
        models = {"B0-T1": ([a[f"t1_b0@test2{s}"] for s in ("", "@s1", "@s2")], False),
                  "D-T1": ([a[f"t1_aimD@test2{s}"] for s in ("", "@s1", "@s2")], False),
                  "DH-T1": ([b[f"t1_dh@test2{s}"] for s in ("", "@s1", "@s2")], False)}
        refs = [("DH-T1", "B0-T1"), ("DH-T1", "D-T1"), ("D-T1", "B0-T1")]
    eps = {m: load(p, look) for m, (p, look) in models.items()}
    pd.concat([df.assign(model=m) for m, df in eps.items()]).to_csv(OUT / f"nolook_{task}.csv", index=False)
    rng = np.random.default_rng(0)
    lines = [f"{task}: whole motion without the deliberate look pause (research/work/figs/nolook.py)"]
    for m, df in eps.items():
        s = df[df.success.astype(bool)]
        lines.append(f"  {m:6s} episodes {len(df)}, solved {len(s)}, look pause removed in "
                     f"{(s.look_s > 0).mean():.0%} of solved (median {s.look_s[s.look_s > 0].median() if (s.look_s > 0).any() else 0:.2f} s)")
    for m, ref in refs:
        if m not in eps or ref not in eps:
            continue
        lines.append(f"{m} vs {ref} (units both solved; LDLJ/SPARC closer to 0 = smoother, roughness lower = smoother)")
        for col in ("ldlj_nolook", "sparc_nolook", "rough_nolook", "time_moving_s"):
            x = paired_motion(eps[m], eps[ref], col, 5000, rng)
            if "model_median" not in x:
                continue
            extra = f"  jerk reduction {1 - np.exp(-(x['model_median'] - x['ref_median'])):+.0%}" if col == "ldlj_nolook" else ""
            lines.append(f"  {col:14s} {x['model_median']:9.4f} vs {x['ref_median']:9.4f}  diff {x['median_diff']:+.4f} "
                         f"[{x['lo']:+.4f}, {x['hi']:+.4f}] p={x['p']:.2g}  units {x['n_units']}{extra}")
    txt = "\n".join(lines)
    (OUT / f"nolook_{task}.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1])
