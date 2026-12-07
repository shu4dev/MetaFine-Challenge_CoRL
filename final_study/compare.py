#!/usr/bin/env python3
"""Final-report tables from T3 / T4 run folders: success, instruction following and motion, paired by scene.

    python final_study/compare.py --ref control \\
        --model control='runs/final/rq2/dev/control_s*' \\
        --model smooth='runs/final/rq2/dev/smooth_s*' \\
        --model prior_stage_instr='runs/final/rq2/dev/prior_stage_instr_l1e-3_s*' \\
        --out reports/final/rq2_dev

Each ``--model NAME=GLOB[,GLOB...]`` collects run folders (``tools/run_eval.py`` output; a folder
without ``episodes.csv`` is searched recursively), e.g. one per training seed and torch seed. All
runs of all models should use the same scene-seed file. Writes ``summary.md`` (paste into the
report), ``summary.json`` and ``episodes.csv`` (every episode with its metrics) to ``--out``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from final_study.analysis import find_runs, run_comparison, write_outputs  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", required=True, metavar="NAME=GLOB[,GLOB...]")
    p.add_argument("--ref", required=True, help="model name every other model is compared with")
    p.add_argument("--out", required=True)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--margin", type=float, default=0.05,
                   help="non-inferiority margin on success rate for the abstract's 'at least match' goal")
    p.add_argument("--target", type=float, default=0.20,
                   help="required reduction of median dimensionless jerk in the approach stage")
    p.add_argument("--time-tol", type=float, default=0.0,
                   help="allowed rise of the median completion time, as a fraction (0: not up at all)")
    p.add_argument("--jerk-cols", default="ldlj_approach",
                   help="comma-separated LDLJ columns that must all meet --target "
                        "(T3: ldlj_approach; T4: ldlj_approach_all,ldlj_transport)")
    args = p.parse_args()

    models = {}
    for spec in args.model:
        name, _, globs = spec.partition("=")
        if not globs:
            raise SystemExit(f"--model {spec!r}: expected NAME=GLOB")
        models[name] = find_runs(globs.split(","))
        print(f"[compare] {name}: {len(models[name])} run(s)")
        for r in models[name]:
            print(f"          {r}")
    results = run_comparison(models, args.ref, b=args.bootstrap, seed=args.seed,
                             margin=args.margin, target=args.target, time_tol=args.time_tol,
                             jerk_cols=tuple(args.jerk_cols.split(",")))
    path = write_outputs(results, args.ref, Path(args.out))
    print(path.read_text(encoding="utf-8"))
    print(f"[compare] wrote {path.parent}")


if __name__ == "__main__":
    main()
