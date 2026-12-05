#!/usr/bin/env python3
"""Pick the policy states the expert is branched from (DAgger labels), from dagger/rollout.py output.

    python dagger/branches.py <rollout dir> <out dir> [--per-episode 3] [--clean-prob 0.5]

Per episode, in this order, until --per-episode branches (at least --min-gap steps apart):
  before_wrong  --back steps before the other slider first gets toggled
  arrive        --back steps before the TCP first comes within 3 cm of the midpoint of the sliders,
                the moment the policy commits to one of the two (they are ~1.5 cm apart)
  random        uniform over the steps before either slider is toggled
Branches always come before the first slider toggle: once the policy has pressed the wrong slider it
stays down, so the expert could only demonstrate pressing both.
Episodes that toggled only the target slider ("right") get a single random branch with probability
--clean-prob, so the new data is not made of failures only.
--reset-only takes step 0 of every episode instead (reason "reset"): with dagger/rollout.py --reset-only
these are the start states of fresh expert demos for the equal-budget behaviour-cloning control.

Writes <out>/branches.jsonl and <out>/states/<colour>_<seed>_t<step>.pkl (env state, robot qpos, scene record).
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

ARRIVE_CM = 3.0


def pick(rec: dict, rng: np.random.Generator, per_episode: int, clean_prob: float, back: int,
         min_gap: int) -> list[tuple[int, str]]:
    colour = rec["colour"]
    other = "blue" if colour == "red" else "red"
    tgt_tog = np.asarray(rec[f"{colour}_toggled"], bool)
    oth_tog = np.asarray(rec[f"{other}_toggled"], bool)
    T = int(rec["length"])                      # states 0..T exist; branching at T would label nothing
    any_tog = tgt_tog | oth_tog
    end = int(np.argmax(any_tog)) if any_tog.any() else T
    end = max(1, min(end, T))
    picks: list[tuple[int, str]] = []

    def add(t: int, reason: str) -> None:
        t = int(np.clip(t, 0, end - 1))
        if len(picks) < per_episode and all(abs(t - u) >= min_gap for u, _ in picks):
            picks.append((t, reason))

    if rec["outcome"] == "right":
        if rng.random() < clean_prob:
            add(int(rng.integers(0, end)), "random")
        return picks
    if oth_tog.any():
        add(int(np.argmax(oth_tog)) - back, "before_wrong")
    mid = (rec["points"][colour] + rec["points"][other]) / 2
    near = np.linalg.norm(np.asarray(rec["tcp"]) - mid, axis=1) < ARRIVE_CM / 100
    if near.any():
        add(int(np.argmax(near)) - back, "arrive")
    for _ in range(20 * per_episode):
        if len(picks) >= per_episode:
            break
        add(int(rng.integers(0, end)), "random")
    return picks


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rollouts", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--per-episode", type=int, default=3)
    p.add_argument("--clean-prob", type=float, default=0.5)
    p.add_argument("--back", type=int, default=10, help="steps before an event to branch at (20 Hz)")
    p.add_argument("--min-gap", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--reset-only", action="store_true", help="one branch per episode at step 0 (reason 'reset')")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    (args.out / "states").mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(args.rollouts.glob("*.pkl")):
        rec = pickle.loads(f.read_bytes())
        picks = [(0, "reset")] if args.reset_only else pick(rec, rng, args.per_episode, args.clean_prob, args.back,
                                                             args.min_gap)
        for t, reason in picks:
            name = f"{rec['colour']}_{rec['seed']}_t{t:03d}"
            with open(args.out / "states" / f"{name}.pkl", "wb") as g:
                pickle.dump({"state": rec["states"][t], "scene": rec["scene"], "seed": rec["seed"],
                             "colour": rec["colour"], "t": t, "qpos": np.asarray(rec["qpos"][t])},
                            g, protocol=pickle.HIGHEST_PROTOCOL)
            rows.append({"name": name, "seed": rec["seed"], "colour": rec["colour"], "t": t, "reason": reason,
                         "episode_outcome": rec["outcome"], "episode_length": int(rec["length"])})
    with open(args.out / "branches.jsonl", "w") as g:
        g.writelines(json.dumps(r) + "\n" for r in rows)
    by = {}
    for r in rows:
        by[r["reason"]] = by.get(r["reason"], 0) + 1
    print(f"[branches] {len(rows)} branches from {len(list(args.rollouts.glob('*.pkl')))} episodes: {by}")


if __name__ == "__main__":
    main()
