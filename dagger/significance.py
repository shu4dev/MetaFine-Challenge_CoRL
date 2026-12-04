#!/usr/bin/env python3
"""Is an arm's official success rate really higher than the reference (Josh's baseline B0)?

    python dagger/significance.py --ref b0 --arm t3_bckp [--arm t3_dkpf_r2 ...] [--set test] \\
        [--runs dagger/work/runs.tsv] [--boot 10000]

Runs come from runs.tsv (the latest run per name). A model's runs are every name
    <model>[@ts<training seed>][@test][@s<torch seed>]
of the chosen evaluation set (--set test: names with @test, the held-out scenes of
dagger/make_test_seeds.py; --set dev: names without). Several training seeds (@ts) of an arm and several
torch seeds (@s) of a model are pooled: each episode (scene seed, instruction colour) gets the mean
success over that model's runs. Then, over the episodes every run shares,

  dSR = mean over episodes of (arm success - ref success)

with a 95 % CI from a bootstrap over SCENES (both instructions of a scene resampled together) and a
two-sided p value from a scene-level sign-flip permutation test (exact for the paired design: under
"no difference", swapping which model got which result within a scene changes nothing). The same is
reported for the strict outcome right-only (only the instructed slider toggled). Per run: SR and right-only
with Wilson 95 % CIs, and the exact McNemar test of every single arm run against every ref run.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def latest_runs(tsv: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for line in tsv.read_text().splitlines():
        if line.strip():
            name, path = line.split("\t")[:2]
            out[name] = Path(path)
    return out


def runs_of(model: str, runs: dict[str, Path], eval_set: str) -> dict[str, Path]:
    pat = re.compile(rf"^{re.escape(model)}(@ts\d+)?{'@test' if eval_set == 'test' else ''}(@s\d+)?$")
    return {n: p for n, p in runs.items() if pat.match(n)}


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_test(diff: np.ndarray, scene: np.ndarray, boot: int, rng: np.random.Generator) -> tuple[float, float, float, float]:
    """Mean of per-episode differences, bootstrap 95 % CI over scenes, sign-flip p over scenes."""
    scenes, inv = np.unique(scene, return_inverse=True)
    s_sum = np.bincount(inv, weights=diff)
    s_cnt = np.bincount(inv)
    mean = s_sum.sum() / s_cnt.sum()
    idx = rng.integers(0, len(scenes), size=(boot, len(scenes)))
    boots = s_sum[idx].sum(1) / s_cnt[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(boot, len(scenes)))
    null = (signs * s_sum).sum(1) / s_cnt.sum()
    p = (np.sum(np.abs(null) >= abs(mean) - 1e-12) + 1) / (boot + 1)
    return float(mean), float(lo), float(hi), float(p)


def main() -> None:
    import pandas as pd

    from dagger.analyze import load

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", default="b0")
    p.add_argument("--arm", action="append", required=True)
    p.add_argument("--set", choices=("dev", "test"), default="test", dest="eval_set")
    p.add_argument("--runs", type=Path, default=REPO / "dagger/work/runs.tsv")
    p.add_argument("--boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    runs = latest_runs(args.runs)
    rng = np.random.default_rng(args.seed)
    models = [args.ref] + args.arm
    per_model: dict[str, dict[str, pd.DataFrame]] = {}
    for m in models:
        found = runs_of(m, runs, args.eval_set)
        if not found:
            raise SystemExit(f"no {args.eval_set} runs of {m} in {args.runs}")
        per_model[m] = {n: load(path) for n, path in sorted(found.items())}

    print(f"== per run ({args.eval_set} scenes; SR = official success; right-only = only the instructed slider)")
    rows = []
    for m in models:
        for n, e in per_model[m].items():
            k, r, N = int(e.success.sum()), int(e.right_only.sum()), len(e)
            lo, hi = wilson(k, N)
            rows.append({"model": m, "run": n, "episodes": N, "SR": round(k / N, 3), "SR 95% CI": f"[{lo:.3f}, {hi:.3f}]",
                         "right-only": round(r / N, 3), "right/wrong/both/none": "/".join(
                             str(int((e.outcome == o).sum())) for o in ("right", "wrong", "both", "none"))})
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).to_string(index=False))

    def pooled(m: str, col: str) -> pd.Series:
        frames = [e[col].astype(float) for e in per_model[m].values()]
        common = frames[0].index
        for f in frames[1:]:
            common = common.intersection(f.index)
        return pd.concat([f.loc[common] for f in frames], axis=1).mean(axis=1)

    ref_runs = per_model[args.ref]
    for arm in args.arm:
        print(f"\n== {arm} vs {args.ref} ({args.eval_set} scenes; {len(per_model[arm])} {arm} run(s) x "
              f"{len(ref_runs)} {args.ref} run(s), episodes paired by scene and instruction)")
        for col, label in (("success", "official SR"), ("right_only", "right-only")):
            a, r = pooled(arm, col), pooled(args.ref, col)
            idx = a.index.intersection(r.index)
            diff = (a.loc[idx] - r.loc[idx]).to_numpy()
            scene = np.array([s for s, _ in idx])
            mean, lo, hi, pval = paired_test(diff, scene, args.boot, rng)
            verdict = ("higher" if lo > 0 else "lower" if hi < 0 else "not distinguishable")
            print(f"  {label:<12} {args.ref} {r.loc[idx].mean():.3f} -> {arm} {a.loc[idx].mean():.3f}: "
                  f"d = {mean:+.3f} [{lo:+.3f}, {hi:+.3f}], p = {pval:.4f} ({len(np.unique(scene))} scenes, "
                  f"{len(idx)} episodes) -> {verdict}")
        print("  McNemar per run pair (official success; b = only ref succeeded, c = only arm succeeded):")
        for an, ae in per_model[arm].items():
            for rn, re_ in ref_runs.items():
                x, y = re_.success.align(ae.success, join="inner")
                b, c = int((x & ~y).sum()), int((~x & y).sum())
                print(f"    {an} vs {rn}: b={b} c={c} net {c - b:+d}, p = {mcnemar_p(b, c):.4f}")


if __name__ == "__main__":
    main()
