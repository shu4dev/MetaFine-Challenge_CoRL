#!/usr/bin/env python3
"""Chunk-boundary jerk of tools/run_eval.py runs (plans/rtc-chunk-boundary.md).

Per episode, from episodes/<id>.npz: d2[t] = mean over the 7 arm dims of |a[t+1] - 2 a[t] + a[t-1]|,
t = 1..T-2. With n executed actions per chunk (run.json n_action_steps), boundary steps are t mod n in {n-1, 0}
(n-1 <= t <= T-2: the only stencils that cross a chunk switch), rebound steps are t mod n == 1 after a switch
(t >= n+1), all other steps are interior. Episodes with no boundary step (T <= n) give NaN there and are left
out of boundary statistics. LDLJ and SPARC of the end-effector path are tools/make_report.py's.

    python tools/boundary_jerk.py CTRL25 RTC25 [CTRL10 RTC10]

Prints Table R1 (one row per run, solved episodes), Table R2 (each control/RTC pair on the episodes both
solve) and the plan's verdict for the first pair.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
from cfpo.util import outcomes  # noqa: E402
from tools.make_report import log_dimensionless_jerk, sparc, wilson  # noqa: E402

REF_SR = 0.535  # merged seed-1001 model, n=25, same scenes (eval_runs/pi0_toggle_switch_table_s1001/2026-11-03_165217)


def roughness(a: np.ndarray, n: int) -> dict:
    a = np.asarray(a, dtype=np.float64)[:, :7]
    t = np.arange(1, len(a) - 1)
    d2 = np.abs(a[2:] - 2 * a[1:-1] + a[:-2]).mean(1) if len(t) else np.zeros(0)
    bnd = np.isin(t % n, [n - 1, 0])
    reb = (t % n == 1) & (t >= n + 1)
    inner = ~bnd & ~reb
    m = lambda x: float(x.mean()) if len(x) else np.nan  # noqa: E731
    out = {"boundary": m(d2[bnd]), "interior": m(d2[inner]), "overall": m(d2), "rebound": m(d2[reb]),
           "abs_a_boundary": m(np.abs(a[t[bnd]]))}
    out["ratio"] = out["boundary"] / out["interior"] if out["interior"] > 0 else np.nan
    return out


def _selfcheck() -> None:  # a ramp with a 0.1 jump at every switch: only boundary stencils see it
    t = np.arange(60)
    r = roughness(np.repeat((0.01 * t + 0.1 * (t // 25))[:, None], 8, 1), 25)
    assert abs(r["boundary"] - 0.1) < 1e-9 and r["interior"] < 1e-9 and r["rebound"] < 1e-9, r


def load(run: Path) -> tuple[dict, pd.DataFrame]:
    info = json.loads((run / "run.json").read_text())
    n = info.get("n_action_steps") or 50
    e = outcomes("t3", run).set_index("episode_id")
    rows = []
    for eid, r in e.iterrows():
        z = np.load(run / r.traj_file)
        pos, dt = z["tcp_pose"][:, :3], float(z["dt"])
        speed = np.linalg.norm(np.diff(pos, axis=0), axis=1) / dt if len(pos) > 1 else np.zeros(0)
        rows.append({"episode_id": eid, **roughness(z["action"], n),
                     "ldlj": log_dimensionless_jerk(pos, dt), "sparc": sparc(speed, dt)})
    e = e.join(pd.DataFrame(rows).set_index("episode_id"))
    info["label"] = f"n={n}, {'RTC' if info.get('rtc') else 'control'}"
    return info, e


def med(x: pd.Series) -> str:
    x = x.dropna()
    return f"{x.mean():.4f} / {x.median():.4f} [{x.quantile(.25):.4f}, {x.quantile(.75):.4f}]"


def table_r1(runs: list[tuple[dict, pd.DataFrame]]) -> None:
    print("Table R1 (roughness, ratio, LDLJ, SPARC, time over each arm's solved episodes; mean / median [IQR])\n")
    print("| arm | SR [95% CI] | right / wrong / both / none | boundary | interior | overall | rebound "
          "| boundary/interior | LDLJ | SPARC | completion time s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for info, e in runs:
        k, n = int(e.success.sum()), len(e)
        lo, hi = wilson(k, n)
        s, o = e[e.success], e.outcome.value_counts()
        print(f"| {info['label']} | {k / n:.3f} [{lo:.3f}, {hi:.3f}] | "
              f"{' / '.join(str(int(o.get(c, 0))) for c in ('right', 'wrong', 'both', 'none'))} | "
              + " | ".join(med(s[c]) for c in ("boundary", "interior", "overall", "rebound", "ratio"))
              + f" | {s.ldlj.median():.2f} | {s.sparc.median():.2f} | {med(s.completion_time_s)} |")


def compare(ctrl: pd.DataFrame, rtc: pd.DataFrame, n_boot: int = 2000) -> dict:
    ids = ctrl.index.intersection(rtc.index)
    c, r = ctrl.loc[ids], rtc.loc[ids]
    both = ids[c.success.values & r.success.values]
    ok = both[c.loc[both, "boundary"].notna().values & r.loc[both, "boundary"].notna().values]
    cb, rb = c.loc[ok, "boundary"], r.loc[ok, "boundary"]
    # SR difference with a scene bootstrap: a scene (seed) carries both colours
    diff = (r.success.astype(float) - c.success.astype(float)).groupby(c.seed).agg(["sum", "count"])
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(diff), (n_boot, len(diff)))
    boot = diff["sum"].values[pick].sum(1) / diff["count"].values[pick].sum(1)
    return {
        "paired": len(both), "paired_boundary": len(ok),
        "boundary": (cb.median(), rb.median()), "rel": rb.median() / cb.median() - 1,
        "rel_mean": rb.mean() / cb.mean() - 1, "p": wilcoxon(rb.values, cb.values).pvalue if len(ok) else np.nan,
        "ratio": (c.loc[ok, "ratio"].median(), r.loc[ok, "ratio"].median()),
        "abs_a": r.loc[ok, "abs_a_boundary"].median() / c.loc[ok, "abs_a_boundary"].median(),
        "dsr": r.success.mean() - c.success.mean(), "dsr_ci": tuple(np.percentile(boot, [2.5, 97.5])),
        "time": r.loc[both, "completion_time_s"].median() / c.loc[both, "completion_time_s"].median() - 1,
        "overall": (c.loc[both, "overall"].median(), r.loc[both, "overall"].median()),
        "sr": (c.success.mean(), r.success.mean()),
    }


def verdict(x: dict) -> str:
    conds = {"boundary roughness >= 30% lower (paired medians)": x["rel"] <= -0.30, "Wilcoxon p < 0.05": x["p"] < 0.05,
             "boundary/interior ratio lower": x["ratio"][1] < x["ratio"][0],
             "boundary mean |a| >= 80% of control": x["abs_a"] >= 0.80, "SR not lower by more than 0.07": x["dsr"] >= -0.07,
             "median completion time not longer by more than 5%": x["time"] <= 0.05}
    failed = [k for k, v in conds.items() if not v]
    if x["rel"] > -0.10 or x["dsr"] < -0.07:
        v = "FAIL"
    else:
        v = "PASS" if not failed else "PARTIAL"
    if abs(x["sr"][0] - REF_SR) > 0.05:
        return (f"INCONCLUSIVE (control SR {x['sr'][0]:.3f} is not within +-0.05 of {REF_SR}); "
                f"criteria alone would give {v}" + (f", failed: {'; '.join(failed)}" if failed else ""))
    return v + (f"; failed: {'; '.join(failed)}" if failed else "")


def main() -> None:
    _selfcheck()
    runs = [load(Path(p)) for p in sys.argv[1:]]
    if len(runs) < 2 or len(runs) % 2:
        raise SystemExit(__doc__)
    table_r1(runs)
    print("\nTable R2 (RTC vs control on episodes both arms solve; boundary statistics leave out T <= n)\n")
    print("| pair | boundary median ctrl -> RTC | change (paired medians) | change (means) | Wilcoxon p "
          "| paired episodes (boundary) | boundary/interior ctrl -> RTC | SR diff [95% CI] "
          "| boundary mean abs(a) ratio | completion time change |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    res = []
    for (ci, ce), (ri, re) in zip(runs[::2], runs[1::2]):
        x = compare(ce, re)
        res.append(x)
        print(f"| {ri['label']} vs {ci['label']} | {x['boundary'][0]:.4f} -> {x['boundary'][1]:.4f} | {x['rel']:+.1%} "
              f"| {x['rel_mean']:+.1%} | {x['p']:.2g} | {x['paired']} ({x['paired_boundary']}) "
              f"| {x['ratio'][0]:.2f} -> {x['ratio'][1]:.2f} | {x['dsr']:+.3f} [{x['dsr_ci'][0]:+.3f}, {x['dsr_ci'][1]:+.3f}] "
              f"| {x['abs_a']:.2f} | {x['time']:+.1%} |")
    print(f"\nVerdict ({runs[1][0]['label']} vs {runs[0][0]['label']}): {verdict(res[0])}")
    if len(runs) == 4:  # reported without a bar: does n=10 with RTC beat the n=25 control on SR and overall roughness?
        x = compare(runs[0][1], runs[3][1])
        print(f"n=10 RTC vs n=25 control: SR {x['sr'][1]:.3f} vs {x['sr'][0]:.3f}; overall roughness (paired "
              f"medians, {x['paired']} both solved) {x['overall'][1]:.4f} vs {x['overall'][0]:.4f}; beats on both: "
              f"{'yes' if x['sr'][1] > x['sr'][0] and x['overall'][1] < x['overall'][0] else 'no'}")


if __name__ == "__main__":
    main()
