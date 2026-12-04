#!/usr/bin/env python3
"""Run a pi0 policy on T3 jobs and keep what DAgger needs to branch the expert off its states.

    python dagger/rollout.py --policy-path <model or LoRA checkpoint> --jobs dagger/jobs/r1.txt --out <dir> \\
        [--hint keypoint|crop] [--n-action-steps 25]

jobs: one "seed colour" per line. Env, policy loading and the step loop are the official eval's
(eval/eval_toggle_switch.py, utils/eval_common.run_episode), so the policy visits the states it
visits in evaluation. Per episode it writes
  <out>/<colour>_<seed>.pkl     env state after reset and after every step, TCP position, which
                                sliders are toggled, both slider grasp points, the scene record
  <out>/frame0/<colour>_<seed>.png   first base-camera frame
and <out>/rollouts.csv summarises all episodes. Finished episodes are skipped on a rerun.

--reset-only records only the state right after env.reset(seed) (no policy, outcome "reset"): the start
states of fresh expert demos for the equal-budget behaviour-cloning control (dagger/run.sh bc).
Several --jobs files are concatenated.
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

COLOURS = ("red", "blue")


def _flag(info: dict, key: str) -> bool:
    v = info.get(key, False)
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return bool(np.asarray(v).reshape(-1)[0]) if np.size(v) else False


def _xyz(p) -> np.ndarray:
    if hasattr(p, "detach"):
        p = p.detach().cpu().numpy()
    return np.asarray(p, dtype=np.float32).reshape(-1)[:3]


def _qpos(obs: dict) -> np.ndarray:
    q = obs["agent"]["qpos"]
    if hasattr(q, "detach"):
        q = q.detach().cpu().numpy()
    return np.asarray(q, dtype=np.float32).reshape(-1)


def slider_points(base) -> dict[str, np.ndarray]:
    """World position of each colour's slider grasp point (as in gmm_test/color_mask/aim.py)."""
    from utils.grasp_compute import get_grasp_pose_from_config

    out = {}
    for c in COLOURS:
        gid = base._LINK_TO_JOINT_ID[base.scene_builder.switch_color[c]]
        out[c] = _xyz(get_grasp_pose_from_config(base, "button", grasp_id=int(gid)).p)
    return out


def read_jobs(path: Path) -> list[tuple[int, str]]:
    jobs = []
    for line in Path(path).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            seed, colour = line.split()
            assert colour in COLOURS, line
            jobs.append((int(seed), colour))
    return jobs


def outcome(red: bool, blue: bool, colour: str) -> str:
    """right / wrong / both / none, relative to the instructed colour."""
    target, other = (red, blue) if colour == "red" else (blue, red)
    return "both" if target and other else "right" if target else "wrong" if other else "none"


def rollout_one(env, policy, pre, post, cfg: dict, seed: int, colour: str, max_steps: int) -> dict:
    import torch
    from mani_skill.utils import common

    from dagger.hints import scene_info
    from utils.eval_common import _extract_success, adapt_action, maniskill_obs_to_batch

    task = cfg["variants"][colour]
    if policy is not None:
        policy.reset()
    obs, info = env.reset(seed=int(seed))
    base = env.unwrapped
    rgb0 = np.asarray(common.to_numpy(obs["sensor_data"]["base_camera"]["rgb"]), np.uint8)
    rgb0 = rgb0.reshape(rgb0.shape[-3:])
    rec = {"seed": int(seed), "colour": colour, "instruction": task, "points": slider_points(base),
           "scene": scene_info(rgb0, colour), "frame0": rgb0,
           "states": [common.to_numpy(base.get_state_dict())], "tcp": [_xyz(base.agent.tcp.pose.p)],
           "qpos": [_qpos(obs)], "red_toggled": [False], "blue_toggled": [False], "actions": []}
    env_dim = int(np.prod(env.action_space.shape))
    success = False
    for _ in range(int(max_steps) if policy is not None else 0):
        batch = pre(maniskill_obs_to_batch(obs, task))
        with torch.inference_mode():
            action = policy.select_action(batch)
        act = adapt_action(np.atleast_2d(np.asarray(post(action), dtype=np.float32)), env_dim, 0.0)[0]
        obs, _r, _te, _tr, info = env.step(act)
        rec["actions"].append(act.copy())
        rec["states"].append(common.to_numpy(base.get_state_dict()))
        rec["tcp"].append(_xyz(base.agent.tcp.pose.p))
        rec["qpos"].append(_qpos(obs))
        rec["red_toggled"].append(_flag(info, "red_toggled"))
        rec["blue_toggled"].append(_flag(info, "blue_toggled"))
        if _extract_success(info):
            success = True
            break
    ev = base.evaluate()
    for k in ("tcp", "qpos", "actions", "red_toggled", "blue_toggled"):
        rec[k] = np.asarray(rec[k])
    rec.update(success=success, length=len(rec["actions"]),
               outcome=outcome(_flag(ev, "red_toggled"), _flag(ev, "blue_toggled"), colour)
               if policy is not None else "reset")
    return rec


SUMMARY_KEYS = ["seed", "colour", "success", "outcome", "length", "min_dist_target_cm", "min_dist_other_cm",
                "slider_gap_cm", "scene_found"]


def summary_row(rec: dict) -> dict:
    p_t = rec["points"][rec["colour"]]
    p_o = rec["points"]["blue" if rec["colour"] == "red" else "red"]
    d_t = np.linalg.norm(rec["tcp"] - p_t, axis=1)
    d_o = np.linalg.norm(rec["tcp"] - p_o, axis=1)
    return {"seed": rec["seed"], "colour": rec["colour"], "success": int(rec["success"]),
            "outcome": rec["outcome"], "length": rec["length"],
            "min_dist_target_cm": round(100 * float(d_t.min()), 2),
            "min_dist_other_cm": round(100 * float(d_o.min()), 2),
            "slider_gap_cm": round(100 * float(np.linalg.norm(p_t - p_o)), 2),
            "scene_found": int(rec["scene"] is not None)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--policy-path", default=None, help="model folder or LoRA checkpoint (dagger/lora.py)")
    p.add_argument("--reset-only", action="store_true", help="only the reset state of every job, no policy")
    p.add_argument("--jobs", required=True, type=Path, nargs="+")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--hint", choices=("none", "keypoint", "crop"), default="none")
    p.add_argument("--crop", type=int, default=None, help="crop size for --hint crop (default dagger.hints.CROP)")
    p.add_argument("--n-action-steps", type=int, default=25)
    p.add_argument("--torch-seed", type=int, default=0, help="per-episode noise seed = this * 1000003 + scene seed")
    p.add_argument("--config", default="eval/configs/toggle_switch_table.yaml")
    p.add_argument("--tokenizer-path", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=None, help="only the first N jobs")
    args = p.parse_args()
    if bool(args.policy_path) == args.reset_only:
        raise SystemExit("pass --policy-path, or --reset-only without a policy")

    import torch
    from PIL import Image

    from dagger.hints import CROP, enable_hint
    from eval.eval_toggle_switch import _make_env, _variant_extra
    from dagger.lora import load_policy
    from utils.eval_common import build_base_env_kwargs, load_task_config

    jobs = [j for f in args.jobs for j in read_jobs(f)][: args.limit]
    out = args.out
    (out / "frame0").mkdir(parents=True, exist_ok=True)
    (out / "summary").mkdir(exist_ok=True)
    todo = [(s, c) for s, c in jobs if not (out / f"{c}_{s}.pkl").exists()]
    print(f"[rollout] {len(jobs)} jobs, {len(jobs) - len(todo)} done already -> {out}", flush=True)

    if todo:
        cfg = load_task_config(REPO / args.config)
        policy = pre = post = None
        if not args.reset_only:
            policy, pre, post = load_policy(args.policy_path, device=args.device, tokenizer_path=args.tokenizer_path)
            policy.config.n_action_steps = args.n_action_steps
            policy.reset()
            enable_hint(policy, args.hint, args.crop or CROP)
        envs = {c: _make_env(build_base_env_kwargs(cfg, extra=_variant_extra(cfg, c))) for c in COLOURS}
        max_steps = int(cfg.get("max_episode_steps", 300))
        try:
            for i, (seed, colour) in enumerate(todo, 1):
                torch.manual_seed(args.torch_seed * 1000003 + seed)
                rec = rollout_one(envs[colour], policy, pre, post, cfg, seed, colour, max_steps)
                name = f"{colour}_{seed}"
                Image.fromarray(rec.pop("frame0")).save(out / "frame0" / f"{name}.png")
                with open(out / f"{name}.pkl.tmp", "wb") as f:
                    pickle.dump(rec, f, protocol=pickle.HIGHEST_PROTOCOL)
                os.replace(out / f"{name}.pkl.tmp", out / f"{name}.pkl")
                row = summary_row(rec)
                (out / "summary" / f"{name}.csv").write_text(",".join(map(str, row.values())) + "\n")
                print(f"[rollout {i}/{len(todo)}] {name}: {row['outcome']} success={row['success']} "
                      f"len={row['length']}", flush=True)
        finally:
            for e in envs.values():
                e.close()

    rows = [dict(zip(SUMMARY_KEYS, (out / "summary" / f"{c}_{s}.csv").read_text().strip().split(",")))
            for s, c in jobs if (out / "summary" / f"{c}_{s}.csv").exists()]
    with open(out / "rollouts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_KEYS)
        w.writeheader()
        w.writerows(rows)
    n = len(rows)
    if args.reset_only:
        print(f"[rollout] {n} reset states, {sum(r['scene_found'] == '1' for r in rows)} with both sliders found",
              flush=True)
        return
    count = {k: sum(r["outcome"] == k for r in rows) for k in ("right", "wrong", "both", "none")}
    print(f"[rollout] {n} episodes: SR {sum(int(r['success']) for r in rows) / max(n, 1):.3f}; "
          f"right/wrong/both/none = {count['right']}/{count['wrong']}/{count['both']}/{count['none']}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
