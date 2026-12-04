#!/usr/bin/env python3
"""Fresh T3 scenes for DAgger rollouts: seeds that are neither training demos nor dev eval seeds.

    python dagger/make_jobs.py dagger/jobs/r1.txt --n 100 --rng 1
    python dagger/make_jobs.py dagger/jobs/r2.txt --n 100 --rng 2 --exclude dagger/jobs/r1.txt

Each seed is written twice ("seed red", "seed blue"), so every scene is rolled out with both
instructions, as in the Understanding eval. All arms of a round share the same job file.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=100, help="number of scenes")
    p.add_argument("--rng", type=int, required=True)
    p.add_argument("--exclude", nargs="*", default=[], help="earlier job files")
    args = p.parse_args()

    from utils.eval_common import load_task_config, load_train_seeds

    cfg = load_task_config(REPO / "eval/configs/toggle_switch_table.yaml")
    taken = set(load_train_seeds(cfg["train_demo_jsons"]))
    taken.add(723909)  # missing from the blue demo json (docs/SETUP.md, known upstream defect)
    for f in (REPO / "eval/seeds").rglob("*.json"):
        taken |= {int(s) for s in json.loads(f.read_text())["seeds"]}
    for f in args.exclude:
        taken |= {int(line.split()[0]) for line in Path(f).read_text().splitlines() if line.strip()}
    lo, hi = cfg["seed_select"]["seed_range"]
    rng = random.Random(args.rng)
    seeds: list[int] = []
    while len(seeds) < args.n:
        s = rng.randrange(lo, hi)
        if s not in taken:
            taken.add(s)
            seeds.append(s)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(f"{s} {c}\n" for s in seeds for c in ("red", "blue")))
    print(f"{args.out}: {len(seeds)} scenes x red/blue")


if __name__ == "__main__":
    main()
