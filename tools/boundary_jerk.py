#!/usr/bin/env python3
"""Chunk-boundary jerk of tools/run_eval.py runs (plans/rtc-chunk-boundary.md, plans/rtc-guidance-sweep.md).

Per episode, from episodes/<id>.npz: d2[t] = mean over the 7 arm dims of |a[t+1] - 2 a[t] + a[t-1]|,
t = 1..T-2. With n executed actions per chunk (run.json n_action_steps), boundary steps are t mod n in {n-1, 0}
(n-1 <= t <= T-2: the only stencils that cross a chunk switch), rebound steps are t mod n == 1 after a switch
(t >= n+1), all other steps are interior. Episodes with no boundary step (T <= n) give NaN there and are left
out of boundary statistics.

    python tools/boundary_jerk.py RUN [RUN ...]

Prints Table R1 (one row per run, medians over its solved episodes), Table R2 (every RTC run against the
control with the same n and seeds file, on the episodes both solve, with the criteria of
plans/rtc-guidance-sweep.md Step 4 and its PARTIAL screen), the candidate, and each n=10 RTC run against
the n=25 control.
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
from tools.make_report import wilson  # noqa: E402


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
    x = {"rel": -0.3, "p": 0.01, "ratio": (2.0, 1.0), "abs_a": 0.8, "dsr": 0.53 - 0.60, "time": 0.05}
    assert not failed(x) and failed({**x, "dsr": -0.075}) == ["SR drop <= 0.07"], failed(x)


def load(run: Path) -> tuple[dict, pd.DataFrame]:
    info = json.loads((run / "run.json").read_text())
    n = info.get("n_action_steps") or 50
    e = outcomes("t3", run).set_index("episode_id")
    rows = [{"episode_id": eid, **roughness(np.load(run / r.traj_file)["action"], n)} for eid, r in e.iterrows()]
    e = e.join(pd.DataFrame(rows).set_index("episode_id"))
    info["n"], info["W"] = n, (info.get("rtc_max_guidance") or 0) if info.get("rtc") else 0
    info["label"] = f"n={n}, W={info['W']:g}" if info.get("rtc") else f"n={n}, control"
    return info, e


def table_r1(runs: list[tuple[dict, pd.DataFrame]]) -> None:
    print("Table R1 (roughness, ratio and completion time: medians over each arm's solved episodes)\n")
    print("| n | W | SR [95% CI] | right / wrong / both / none | boundary | interior | overall "
          "| boundary/interior | completion time s |")
    print("|---|---|---|---|---|---|---|---|---|")
    for info, e in runs:
        k, n = int(e.success.sum()), len(e)
        lo, hi = wilson(k, n)
        s, o = e[e.success], e.outcome.value_counts()
        print(f"| {info['n']} | {info['W']:g} | {k / n:.3f} [{lo:.3f}, {hi:.3f}] | "
              f"{' / '.join(str(int(o.get(c, 0))) for c in ('right', 'wrong', 'both', 'none'))} | "
              + " | ".join(f"{s[c].median():.4f}" for c in ("boundary", "interior", "overall"))
              + f" | {s.ratio.median():.2f} | {s.completion_time_s.median():.2f} |")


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


def failed(x: dict, max_drop: float = 0.07, time: bool = True) -> list[str]:
    """Names of the unmet criteria (plan Step 4); max_drop=0.12, time=False is the PARTIAL screen."""
    conds = {"roughness >= 30% lower": x["rel"] <= -0.30, "p < 0.05": x["p"] < 0.05,
             "ratio lower": x["ratio"][1] < x["ratio"][0], "|a| >= 80%": x["abs_a"] >= 0.80,
             f"SR drop <= {max_drop}": x["dsr"] >= -max_drop - 1e-9}  # SR steps of 0.005: -0.07 itself passes
    if time:
        conds["time <= +5%"] = x["time"] <= 0.05
    return [k for k, v in conds.items() if not v]


def main() -> None:
    _selfcheck()
    runs = [load(Path(p)) for p in sys.argv[1:]]
    if not runs:
        raise SystemExit(__doc__)
    table_r1(runs)
    key = lambda i: (i["n"], i.get("seeds_file"))  # noqa: E731
    ctrl = {key(i): (i, e) for i, e in runs if not i.get("rtc")}
    print("\nTable R2 (RTC vs the control with the same n and seeds file, on episodes both solve; boundary statistics "
          "leave out T <= n)\n")
    print("| pair | boundary median ctrl -> RTC | change (paired medians) | change (means) | Wilcoxon p "
          "| paired episodes (boundary) | boundary/interior ctrl -> RTC | SR diff [95% CI] "
          "| boundary mean abs(a) ratio | completion time change | criteria met | PARTIAL screen |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    met = []
    for ri, re in runs:
        if not ri.get("rtc") or key(ri) not in ctrl:
            continue
        ci, ce = ctrl[key(ri)]
        x = compare(ce, re)
        f = failed(x)
        if not f:
            met.append((round(x["dsr"], 6), -x["rel"], ri["label"]))
        print(f"| {ri['label']} vs {ci['label']} | {x['boundary'][0]:.4f} -> {x['boundary'][1]:.4f} | {x['rel']:+.1%} "
              f"| {x['rel_mean']:+.1%} | {x['p']:.2g} | {x['paired']} ({x['paired_boundary']}) "
              f"| {x['ratio'][0]:.2f} -> {x['ratio'][1]:.2f} | {x['dsr']:+.3f} [{x['dsr_ci'][0]:+.3f}, {x['dsr_ci'][1]:+.3f}] "
              f"| {x['abs_a']:.2f} | {x['time']:+.1%} | {'yes' if not f else 'no: ' + ', '.join(f)} "
              f"| {'yes' if not failed(x, 0.12, time=False) else 'no'} |")
    # plan Step 4: highest SR difference among arms meeting every criterion; ties to the larger roughness reduction
    best = max(met) if met else None
    print(f"\nCandidate: {best[2]} (SR diff {best[0]:+.3f})" if best else "\nCandidate: none")
    for ri, re in runs:  # reported without a bar: does n=10 with RTC beat the n=25 control on SR and overall roughness?
        if ri.get("rtc") and ri["n"] == 10 and (25, ri.get("seeds_file")) in ctrl:
            x = compare(ctrl[25, ri.get("seeds_file")][1], re)
            print(f"{ri['label']} vs n=25 control: SR {x['sr'][1]:.3f} vs {x['sr'][0]:.3f}; overall roughness (paired "
                  f"medians, {x['paired']} both solved) {x['overall'][1]:.4f} vs {x['overall'][0]:.4f}; beats on both: "
                  f"{'yes' if x['sr'][1] > x['sr'][0] and x['overall'][1] < x['overall'][0] else 'no'}")


if __name__ == "__main__":
    main()
