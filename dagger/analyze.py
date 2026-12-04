#!/usr/bin/env python3
"""Compare T3 Understanding runs (tools/run_eval.py run folders) on what matters for the colour test.

    python dagger/analyze.py [b0=]runs/<baseline> [name=]runs/<a> ...     # first run = reference

Per run: official SR, the four outcomes (right only / wrong only / both / none, from the sliders
toggled at the end of the episode), right-only rate and single-press accuracy right / (right + wrong).
Against the reference, paired by (scene seed, colour): exact McNemar p-values for success and for
right-only (b = only the reference, c = only this run).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

OUTCOMES = ("right", "wrong", "both", "none")


def load(run: Path) -> pd.DataFrame:
    e = pd.read_csv(run / "episodes.csv")
    e = e[e.protocol == "understanding"].copy()
    other = e.variant.map({"red": "blue", "blue": "red"})
    e["outcome"] = "none"
    e.loc[e.toggled == e.variant, "outcome"] = "right"
    e.loc[e.toggled == other, "outcome"] = "wrong"
    e.loc[e.toggled == "both", "outcome"] = "both"
    e["right_only"] = e.outcome == "right"
    e["success"] = e.success.astype(str).str.lower().isin(["true", "1"])
    return e.set_index(["seed", "variant"])


def mcnemar(ref: pd.Series, new: pd.Series) -> str:
    ref, new = ref.align(new, join="inner")
    b, c = int((ref & ~new).sum()), int((~ref & new).sum())
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return f"{c - b:+d} (p={p:.3f})"


def main() -> None:
    runs = [(a.split("=", 1) if "=" in a else (Path(a).name, a)) for a in sys.argv[1:]]
    if not runs:
        raise SystemExit(__doc__)
    ref = load(Path(runs[0][1]))
    rows = []
    for i, (name, path) in enumerate(runs):
        e = load(Path(path))
        n = len(e)
        k = e.outcome.value_counts().reindex(OUTCOMES, fill_value=0)
        row = {"run": name, "n": n, "SR": round(e.success.mean(), 3),
               "right/wrong/both/none": "/".join(str(int(k[o])) for o in OUTCOMES),
               "right_only": round(k["right"] / n, 3),
               "single_press_acc": round(k["right"] / max(k["right"] + k["wrong"], 1), 3),
               "len_success": round(e.episode_length[e.success].mean(), 1)}
        if i:
            row["dSuccess vs ref"] = mcnemar(ref.success, e.success)
            row["dRightOnly vs ref"] = mcnemar(ref.right_only, e.right_only)
        rows.append(row)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(pd.DataFrame(rows).set_index("run").fillna(""))


if __name__ == "__main__":
    main()
