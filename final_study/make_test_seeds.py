#!/usr/bin/env python3
"""Lock a fresh T3 test scene set that no earlier experiment has looked at.

Runs the official selection (``eval/select_eval_seeds.py``: planner-solvable for both colours,
disjoint from the training demos) and additionally excludes every scene seed listed in the given
files: the dev seed files, the job lists of the midterm experiments, and any seed list a teammate
used (e.g. the 200 scenes of the instruction study). Adding an exclusion file later only replaces
the seeds it hits; the rest of the list stays the same for the same ``--rng-seed``.

    python final_study/make_test_seeds.py --n-seeds 200 --rng-seed 20261201 \\
        --exclude 'eval/seeds/dev/*.json' 'gmm_test/**/jobs*.txt' 'gmm_test/**/check_jobs.txt' \\
        --out eval/seeds/test/toggle_switch_table_200.json

T4 (dev first, then the test set disjoint from it; ~25 s per seed, three colours per scene):

    python final_study/make_test_seeds.py --config eval/configs/put_blocks_into_boxes.yaml --purpose dev \\
        --n-seeds 100 --rng-seed 20261203 --out eval/seeds/dev/put_blocks_into_boxes_100.json
    python final_study/make_test_seeds.py --config eval/configs/put_blocks_into_boxes.yaml \\
        --n-seeds 200 --rng-seed 20261204 --exclude eval/seeds/dev/put_blocks_into_boxes_100.json \\
        --out eval/seeds/test/put_blocks_into_boxes_200.json

About 2 s per T3 seed on a laptop CPU (no GPU, no rendering). Exclusion files: a seed JSON
(``{"seeds": [...]}``) or a text file whose lines start with a seed.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def read_seeds(path: Path) -> set[int]:
    if path.suffix == ".json":
        return {int(s) for s in json.loads(path.read_text())["seeds"]}
    out = set()
    for line in path.read_text().splitlines():
        tok = line.split()
        if tok and tok[0].lstrip("-").isdigit():
            out.add(int(tok[0]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(_REPO / "eval/configs/toggle_switch_table.yaml"))
    p.add_argument("--n-seeds", type=int, default=200)
    p.add_argument("--rng-seed", type=int, default=20261201)
    p.add_argument("--exclude", nargs="*", default=[], help="glob patterns of seed files to exclude")
    p.add_argument("--out", required=True)
    p.add_argument("--purpose", choices=["test", "dev"], default="test",
                   help="dev: a development set (choices are made on it); test: the locked set")
    args = p.parse_args()

    files = sorted({Path(f) for pat in args.exclude for f in glob.glob(pat, recursive=True)})
    excluded: set[int] = set()
    for f in files:
        s = read_seeds(f)
        print(f"[make_test_seeds] exclude {len(s):4d} seeds from {f}")
        excluded |= s

    import eval.select_eval_seeds as sel
    from utils.eval_common import load_task_config, save_seed_list

    train_only = sel.load_train_seeds
    sel.load_train_seeds = lambda jsons: set(train_only(jsons)) | excluded  # select_seeds skips these
    cfg = load_task_config(args.config)
    seed_range = tuple((cfg.get("seed_select") or {}).get("seed_range") or [0, 1_000_000])
    seeds = sel.select_seeds(cfg, n_seeds=args.n_seeds, seed_range=seed_range, rng_seed=args.rng_seed)
    if len(seeds) < args.n_seeds:
        raise SystemExit(f"only {len(seeds)} of {args.n_seeds} seeds found; raise --max-trials in select_seeds")
    train = set(train_only(cfg.get("train_demo_jsons") or []))
    assert not (set(seeds) & (excluded | train)), "selected a seed that should have been excluded"
    path = save_seed_list(args.out, seeds, meta={
        "task_id": cfg.get("task_id"), "env_id": cfg.get("env_id"), "n_seeds": len(seeds),
        "rng_seed": args.rng_seed, "train_seed_pool_size": len(train), "disjoint_from_train": True,
        "check_variants": (cfg.get("seed_select") or {}).get("check_variants"),
        "excluded_files": [str(f) for f in files], "n_excluded": len(excluded),
        "purpose": ("final-study TEST set: evaluate each final model on it once, after all choices are made "
                    "on the dev seeds. Do not pick checkpoints, lambdas or step counts with it."
                    if args.purpose == "test" else
                    "final-study DEV set: checkpoints, lambdas and step counts are chosen on it."),
    })
    print(f"[make_test_seeds] wrote {len(seeds)} seeds -> {path}")


if __name__ == "__main__":
    main()
