#!/usr/bin/env python3
"""Choice following from Understanding results: commitment rate, choice accuracy, wrong-option share.

    python tools/choice_report.py eval_runs/*/metafine_report.json <run>/official/understanding_summary.json

Input: a ``metafine_report.json`` (``metrics.understanding.confusion``) or an ``understanding_summary.json``
(top-level ``confusion``). Per file, one row per task and one per instruction. Committed = exactly one option
detected; ``both``, ``multi:*`` and ``none`` are not committed and get their own columns. Choice accuracy =
right / committed, wrong-option share w = wrong / committed, both with Wilson 95% intervals.

A T2 (``grasp_move_mug``) summary with ``episodes`` is scored from the episodes instead of the direction
classifier: right = success; true_wrong = grasped, no success, mug moved in another direction;
off_axis_success = success with another classified direction (counted as right); ungrasped_bump = moved
without a grasp (counted as none); committed = committed_clean = right + true_wrong; w = true_wrong / committed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


assert [round(x, 3) for x in wilson(15, 285)] == [0.032, 0.085]  # value quoted in the plan's audit (Q3)


def _true(v) -> bool:
    return str(v).lower() in ("true", "1")


def from_confusion(conf: dict) -> dict:
    rows = {}
    for ins, cells in conf.items():
        hedge = sum(v for k, v in cells.items() if k == "both" or k.startswith("multi"))
        right, none, n = cells.get(ins, 0), cells.get("none", 0), sum(cells.values())
        rows[ins] = dict(episodes=n, right=right, wrong=n - right - hedge - none, hedge=hedge, none=none)
    return rows


def from_t2_episodes(episodes: list) -> dict:
    rows = {}
    for e in episodes:
        ins, moved, grasped = e["instructed"], e["moved"], _true(e["grasped_ever"])
        r = rows.setdefault(ins, dict(episodes=0, right=0, wrong=0, hedge=0, none=0,
                                      off_axis_success=0, ungrasped_bump=0, short_right=0))
        r["episodes"] += 1
        if _true(e["success"]):
            r["right"] += 1
            r["off_axis_success"] += moved != ins
        elif grasped and moved not in (ins, "none"):
            r["wrong"] += 1
        else:
            r["none"] += 1
            r["ungrasped_bump"] += not grasped and moved != "none"
            r["short_right"] += grasped and moved == ins  # right direction, not far enough: an execution miss
    return rows


def _row(name: str, r: dict, src: str) -> str:
    n, comm = r["episodes"], r["right"] + r["wrong"]
    acc, w = (r["right"] / comm, r["wrong"] / comm) if comm else (float("nan"),) * 2
    a_lo, a_hi = wilson(r["right"], comm)
    w_lo, w_hi = wilson(r["wrong"], comm)
    return (f"| {name} | {n} | {comm} | {r['hedge']} | {r['none']} | {comm / n:.3f} | "
            f"{acc:.3f} [{a_lo:.3f}, {a_hi:.3f}] | {w:.3f} [{w_lo:.3f}, {w_hi:.3f}] ({r['wrong']}/{comm}) | {src} |")


def report(path: Path) -> None:
    d = json.loads(path.read_text())
    und = d["metrics"]["understanding"] if "metrics" in d else d
    task = d.get("task_id") or (d.get("meta") or {}).get("task_id") or path.parent.name
    t2_eps = task == "grasp_move_mug" and und.get("episodes")
    rows = from_t2_episodes(und["episodes"]) if t2_eps else from_confusion(und["confusion"])
    total = {k: sum(r[k] for r in rows.values()) for k in next(iter(rows.values()))}
    print(f"\n### {task} (K={len(rows)}, {'episodes' if t2_eps else 'confusion'}) from {path}\n")
    print("| task / instruction | episodes | committed | both or multi | none | commitment rate "
          "| choice accuracy [95% CI] | wrong-option share w [95% CI] | source |")
    print("|---|---|---|---|---|---|---|---|---|")
    print(_row(f"{task} (K={len(rows)})", total, str(path)))
    for ins, r in rows.items():
        print(_row(f"  {ins}", r, ""))
    sr = und.get("per_variant_success_rate") or {}
    print("\nSR per instruction: " + ", ".join(f"{k} {v:.3f}" for k, v in sr.items())
          + f"; overall {und.get('success_rate', float('nan')):.3f}")
    if t2_eps:
        print("raw classifier confusion: " + json.dumps(und["confusion"]))
        for ins, r in [("all", total), *rows.items()]:
            print(f"{ins}: right {r['right']} (off_axis_success {r['off_axis_success']}) / true_wrong {r['wrong']} / "
                  f"none {r['none']} (ungrasped_bump {r['ungrasped_bump']}, short_right {r['short_right']})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+", type=Path)
    for f in p.parse_args().files:
        report(f)


if __name__ == "__main__":
    main()
