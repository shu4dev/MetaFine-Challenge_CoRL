#!/usr/bin/env python3
# Roughness by phase around the T3 look pause (descriptive, no claim; final_study/README.md, T3 gated blending result).
#   python final_study/pause_phases.py    (reads runs/lab/dev: cfpo_c38_s2000, cfpo_c38ha_s2000, cfpo_c38ha_gblend5_s2000)
# Roughness = mean |a[t+1] - 2 a[t] + a[t-1]| over the 7 arm dims (boundary_smooth.py's d2). Successful episodes only.
"""Roughness around the look pause, anchored on the first gripper close (look expert: close at the look pose, then
pause). Pause = the first run of >= 5 still steps (max |arm| <= 0.01) starting at or after close - 5.
approach = moving steps before pause start - K; before = last K steps into the pause; restart = first K steps after;
after = moving steps from pause end + K on. Successful episodes only."""
import glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
K = 10
def runs(m):
    e = np.flatnonzero(np.diff(np.concatenate([[0], m.astype(np.int8), [0]])))
    return list(zip(e[::2], e[1::2]))
def seg_mean(d2, mask):
    ok = mask[2:] & mask[1:-1] & mask[:-2]
    return d2[ok].mean() if ok.any() else np.nan
rows, miss = [], {}
for name, pat in [("c38", "runs/lab/dev/cfpo_c38_s2000/seed*/*"), ("c38ha", "runs/lab/dev/cfpo_c38ha_s2000/seed*/*"),
                  ("gblend", "runs/lab/dev/cfpo_c38ha_gblend5_s2000/seed*/*")]:
    for run in sorted(glob.glob(pat)):
        for f in sorted(Path(run, "episodes").glob("*.npz")):
            z = np.load(f)
            if not bool(z["success"]): continue
            a = np.asarray(z["action"], float); T = len(a)
            g = a[:, 7]; cl = np.flatnonzero(np.sign(g) != np.sign(g[0]))
            if not len(cl): miss[name] = miss.get(name, 0) + 1; continue
            c = cl[0]
            still = np.abs(a[:, :7]).max(1) <= 1e-2
            cand = [(s, e) for s, e in runs(still) if e - s >= 5 and s >= c - 5]
            if not cand: miss[name] = miss.get(name, 0) + 1; continue
            s, e = cand[0]
            d2 = np.abs(a[2:, :7] - 2 * a[1:-1, :7] + a[:-2, :7]).mean(1); t = np.arange(T)
            rows.append(dict(model=name, unit=f"{int(z['seed'])}-{f.stem.rsplit('-',1)[-1]}", close=c, s_minus_c=s - c,
                             pause=e - s, approach=seg_mean(d2, (t < s - K) & ~still),
                             before=seg_mean(d2, (t >= s - K) & (t <= s)), restart=seg_mean(d2, (t >= e - 1) & (t < e + K)),
                             after=seg_mean(d2, (t >= e + K) & ~still)))
d = pd.DataFrame(rows); cols = ["approach", "before", "restart", "after"]
print("missing (no close / no pause):", miss)
print(d.groupby("model", sort=False)[["close", "s_minus_c", "pause"]].median().to_string())
print("\nmedian roughness by phase:")
print(d.groupby("model", sort=False)[cols].median().round(5).to_string())
for c in ["before", "restart", "after"]:
    d[c + "/appr"] = d[c] / d["approach"]
print("\nmedian ratio to the same episode's approach:")
print(d.groupby("model", sort=False)[[c + "/appr" for c in ["before", "restart", "after"]]].median().round(2).to_string())
for a_, b_ in [("c38ha", "c38"), ("gblend", "c38ha"), ("gblend", "c38")]:
    A, B = d[d.model == a_].set_index("unit"), d[d.model == b_].set_index("unit"); u = A.index.intersection(B.index)
    print(f"\n{a_} vs {b_}: {len(u)} paired")
    for c in cols:
        x, y = A.loc[u, c].astype(float), B.loc[u, c].astype(float); k = x.notna() & y.notna()
        print(f"   {c:9s} {x[k].median():.5f} vs {y[k].median():.5f}  {(x[k].median()-y[k].median())/y[k].median():+.0%}  p={wilcoxon(x[k], y[k]).pvalue:.1e}")
