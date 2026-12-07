#!/usr/bin/env python3
"""Apply the pre-registered rules of the T3 mix arm (final_study/README.md, "T3 mix") to compare.py reports.

    python final_study/mix_gate.py dev  reports/final/rq2_dev_mix_s1000  reports/final/rq2_dev_mix_s1000_vs_hinge
    python final_study/mix_gate.py test reports/final/rq2_test_mix_s1000 reports/final/rq2_test_mix_s1000_vs_hinge

The first report is compare.py --ref control, the second --ref hinge_l0.2; both contain the model "mix".
Prints one line per rule and the verdict, and writes gate_<split>.json into the first report's folder.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODEL = "mix"


def vs_ref(report: Path, ref: str) -> dict:
    s = json.loads((report / "summary.json").read_text())
    if s["reference"] != ref:
        raise SystemExit(f"{report}: reference is {s['reference']!r}, expected {ref!r}")
    if MODEL not in s["models"]:
        raise SystemExit(f"{report}: no model {MODEL!r} (have {sorted(s['models'])})")
    return s["models"][MODEL]["vs_ref"]


def smoother(ldlj: dict) -> bool:  # LDLJ closer to 0 = smoother: model - ref > 0, Wilcoxon p < 0.05
    return ldlj["median_diff"] > 0 and ldlj["p"] < 0.05


def time_ok(t: dict, tol: float = 0.05) -> bool:
    return t["model_median"] <= t["ref_median"] * (1 + tol)


def rules(split: str, c: dict, h: dict) -> list[tuple[str, str, bool]]:
    jerk = c["target"]["approach_dj_reduction"]
    t = c["completion_time_s"]
    time_s = f"{t['model_median']:.2f} vs {t['ref_median']:.2f} s ({t['model_median'] / t['ref_median'] - 1:+.1%})"
    hl = h["ldlj_approach"]
    vs_h = f"median diff {hl['median_diff']:+.3f}, p={hl['p']:.2g}, {hl['n_units']} units"
    if split == "dev":
        return [
            ("1a approach jerk vs control down >= 40%", f"{jerk:.0%}", jerk >= 0.40),
            ("1b approach LDLJ smoother than hinge_l0.2", vs_h, smoother(hl)),
            ("2  dSR vs control >= -0.02", f"{c['success']['diff']:+.3f}", c["success"]["diff"] >= -0.02),
            ("3  median time vs control up <= 5%", time_s, time_ok(t)),
        ]
    cs, hs = c["success"], h["success"]
    return [
        ("1a SR vs control: CI lower >= -0.05", f"{cs['diff']:+.3f} [{cs['lo']:+.3f}, {cs['hi']:+.3f}]", cs["lo"] >= -0.05),
        ("1b approach jerk vs control down >= 20%", f"{jerk:.0%}", jerk >= 0.20),
        ("1c median time vs control up <= 5%", time_s, time_ok(t)),
        ("2a SR vs hinge_l0.2: CI lower >= -0.05", f"{hs['diff']:+.3f} [{hs['lo']:+.3f}, {hs['hi']:+.3f}]", hs["lo"] >= -0.05),
        ("2b approach LDLJ smoother than hinge_l0.2", vs_h, smoother(hl)),
    ]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("split", choices=("dev", "test"))
    p.add_argument("vs_control", type=Path, help="compare.py --ref control report folder")
    p.add_argument("vs_hinge", type=Path, help="compare.py --ref hinge_l0.2 report folder")
    a = p.parse_args()
    rs = rules(a.split, vs_ref(a.vs_control, "control"), vs_ref(a.vs_hinge, "hinge_l0.2"))
    passed = all(ok for _, _, ok in rs)
    for name, value, ok in rs:
        print(f"[mix {a.split}] {'PASS' if ok else 'FAIL'}  {name}: {value}")
    verdict = {"dev": ("screen passed: run mix on the test scenes once", "screen failed: DH keeps the hinge"),
               "test": ("mix wins: it replaces the hinge as DH's RQ2 part", "mix does not win: DH keeps the hinge")}
    print(f"[mix {a.split}] {verdict[a.split][0 if passed else 1]}")
    (a.vs_control / f"gate_{a.split}.json").write_text(json.dumps(
        {"split": a.split, "passed": passed, "rules": [{"rule": n, "value": v, "pass": ok} for n, v, ok in rs]},
        indent=1) + "\n")


if __name__ == "__main__":
    main()
