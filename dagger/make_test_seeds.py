#!/usr/bin/env python3
"""Held-out TEST scenes for the final numbers.

The dev scenes (eval/seeds/dev/toggle_switch_table_100.json) chose the hints, the crop size and the arms,
so a claim like "bckp beats the baseline" is checked on scenes nothing was tuned on. Like the dev seeds
they are planner-solvable for both colours (eval/select_eval_seeds.select_seeds runs the demo planner on
every candidate), and they are disjoint from the training demos, every eval/seeds file, the DAgger / BC
job scenes (dagger/jobs/*.txt) and the teammate's job files (gmm_test/**/jobs*.txt).

    python dagger/make_test_seeds.py [--n 200] [--rng 2026] [--procs 8] [--out dagger/jobs/test_seeds_200.json]
                                     [--exclude-json FILE ...]   # e.g. an earlier test set (research iter-017)

The selection runs in --procs processes (one planner env pair each); each process draws from its own
random stream and the results are merged. Output format is that of the dev seed file.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CONFIG = REPO / "eval/configs/toggle_switch_table.yaml"


def excluded_seeds() -> set[int]:
    from utils.eval_common import load_task_config, load_train_seeds

    cfg = load_task_config(CONFIG)
    taken = set(load_train_seeds(cfg["train_demo_jsons"]))
    taken.add(723909)  # missing from the blue demo json, as in dagger/make_jobs.py
    for f in (REPO / "eval/seeds").rglob("*.json"):
        taken |= {int(s) for s in json.loads(f.read_text())["seeds"]}
    for f in list((REPO / "dagger/jobs").glob("*.txt")) + list((REPO / "gmm_test").rglob("jobs*.txt")):
        for line in f.read_text().splitlines():
            head = line.split()[0] if line.strip() else ""
            if head.isdigit():
                taken.add(int(head))
    return taken


def worker(job: tuple[int, int, list[int]]) -> list[int]:
    n, rng_seed, taken = job
    sys.path.insert(0, str(REPO))
    import eval.select_eval_seeds as S
    from utils.eval_common import load_task_config

    exclude = set(taken)
    S.load_train_seeds = lambda _jsons: exclude   # select_seeds looks the name up at call time
    cfg = load_task_config(CONFIG)
    return S.select_seeds(cfg, n_seeds=n, seed_range=tuple(cfg["seed_select"]["seed_range"]), rng_seed=rng_seed)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--rng", type=int, default=2026)
    p.add_argument("--procs", type=int, default=8)
    p.add_argument("--out", type=Path, default=REPO / "dagger/jobs/test_seeds_200.json")
    p.add_argument("--exclude-json", type=Path, nargs="*", default=[], help="seed files whose seeds are excluded too")
    args = p.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; delete it to draw new test scenes")

    taken = excluded_seeds()
    for f in args.exclude_json:
        taken |= {int(s) for s in json.loads(f.read_text())["seeds"]}
    procs = max(1, min(args.procs, args.n))
    sizes = [args.n // procs + (i < args.n % procs) for i in range(procs)]
    mp.set_start_method("spawn")
    with mp.Pool(procs) as pool:
        parts = pool.map(worker, [(k, args.rng * 1000 + i, sorted(taken)) for i, k in enumerate(sizes)])
    seeds: list[int] = []
    for part in parts:
        seeds += [s for s in part if s not in seeds]
    extra = 0
    while len(seeds) < args.n:   # two processes picked the same seed: top up
        extra += 1
        seeds += [s for s in worker((args.n - len(seeds), args.rng * 1000 + procs + extra, sorted(taken | set(seeds))))
                  if s not in seeds]
    seeds = seeds[: args.n]
    assert not set(seeds) & taken
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"seeds": seeds, "meta": {
        "task_id": "toggle_switch_table", "n_seeds": len(seeds), "rng_seed": args.rng, "procs": procs,
        "check_variants": ["red", "blue"], "require_all_variants": True,
        "disjoint_from": "train demos, eval/seeds/**, dagger/jobs/*.txt, gmm_test/**/jobs*.txt"
                         + "".join(f", {f}" for f in args.exclude_json),
        "excluded": len(taken), "made_by": "dagger/make_test_seeds.py"}}, indent=1) + "\n")
    print(f"[test seeds] {len(seeds)} planner-solvable scenes, disjoint from {len(taken)} used seeds -> {args.out}")


if __name__ == "__main__":
    main()
