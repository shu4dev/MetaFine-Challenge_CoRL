#!/usr/bin/env python3
"""Run the official MetaFine eval for one task and store everything in one run folder.

The official ``eval/eval_<task>.py`` runs unchanged, so the scores are the official
ones. A thin wrapper around its ``run_episode`` also saves each episode's per-step
trajectory, and the per-episode results are flattened into ``episodes.csv``::

    runs/<YYYY-MM-DD_HHMMSS>/
      run.json        what ran: command, git commit, policy, task, seeds file, dt, status
      config.yaml     copy of the task config used
      seeds.json      copy of the seed file used
      episodes.csv    one row per episode
      episodes/       one .npz per episode: action, qpos, tcp_pose per step
      official/       the official eval outputs, untouched (summaries + metafine_report.json)

Example::

    python tools/run_eval.py --task toggle_switch_table \\
        --policy-path outputs/<run>/checkpoints/010000/pretrained_model \\
        --seeds eval/seeds/dev/toggle_switch_table_20.json --mode both

``--n-action-steps N`` makes pi0 replan every N actions instead of the checkpoint's value.
``--guidance W`` adds contrastive instruction guidance (tools/guidance.py).
``--target-mask`` feeds the T3 target view (tools/target_mask.py) into pi0's third image slot;
``--target-offset`` appends the target-minus-other slider pixel offset to the state instead/as well.
``--t3-hint keypoint|crop`` adds the dagger/hints.py hint a dagger/train.py checkpoint was trained with.
``--rtc`` turns on real-time chunking (lerobot.policies.rtc): each new chunk is guided toward the unexecuted
rest of the previous one (``--rtc-max-guidance``, ``--rtc-delay``; executes ``--n-action-steps``, default 25).
``--policy-path`` may be a LoRA checkpoint folder (adapter_config.json): it is then loaded on its base
model without merging (dagger/lora.py), i.e. exactly as trained; merged bf16 models lose part of the update.
Any argument not listed below is passed through to the official eval script
(e.g. ``--n-seeds 5``, ``--torch-seed 0``, ``--save-video``).
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

TASK_MODULES = {
    "grasp_part": "eval.eval_grasp_part",
    "grasp_move_mug": "eval.eval_grasp_move_mug",
    "toggle_switch_table": "eval.eval_toggle_switch",
    "put_blocks_into_boxes": "eval.eval_put_blocks",
    "insert_letter": "eval.eval_insert_letter",
}
BASE_COLUMNS = [
    "episode_id", "protocol", "condition", "seed", "variant", "instruction",
    "success", "episode_length", "completion_time_s", "traj_file",
]


def _git_info() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=_REPO, capture_output=True,
                              text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")


def _to_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32).reshape(-1)


class TrajectoryRecorder:
    """Wraps ``run_episode`` to keep per-step robot state; results are unchanged."""

    def __init__(self, run_episode, out_dir: Path, slider_qpos: bool = False):
        self.run_episode = run_episode
        self.slider_qpos = slider_qpos  # T3 slider joints per step (--swap-word-at: was a slider touched before the swap?)
        self.out_dir = out_dir
        self.calls: list[dict] = []
        self.dt: float | None = None
        self.retry = None  # tools/retry_stall.RetryOnStall when --retry-on-stall

    def __call__(self, env, *args, on_step=None, **kwargs):
        base = env.unwrapped
        qpos: list[np.ndarray] = []
        tcp: list[np.ndarray] = []
        sliders: list[np.ndarray] = []

        def record(step_i, obs, info):
            try:
                qpos.append(_to_np(base.agent.robot.get_qpos()))
                tcp.append(_to_np(base.agent.tcp.pose.raw_pose))
            except AttributeError:
                pass
            if self.slider_qpos:
                sliders.append(_to_np(base.target_object.get_qpos()))
            if on_step is not None:
                on_step(step_i, obs, info)

        ep = self.run_episode(env, *args, on_step=record, **kwargs)
        if self.dt is None:
            self.dt = 1.0 / float(getattr(base, "control_freq", 20))
        idx = len(self.calls)
        path = self.out_dir / f"_call{idx:05d}.npz"
        np.savez_compressed(
            path,
            action=np.asarray(ep["actions"], dtype=np.float32),
            qpos=np.asarray(qpos, dtype=np.float32),
            tcp_pose=np.asarray(tcp, dtype=np.float32),
            success=bool(ep["success"]),
            seed=int(ep["seed"]),
            instruction=str(kwargs.get("task", "")),
            dt=np.float32(self.dt),
            **({"slider_qpos": np.asarray(sliders, dtype=np.float32)} if self.slider_qpos else {}),
        )
        self.calls.append({"seed": int(ep["seed"]), "instruction": str(kwargs.get("task", "")),
                           "path": path,
                           **({"retries": self.retry.retries, "first_trigger": self.retry.first_trigger}
                              if self.retry is not None else {})})
        return ep


def enable_rtc(policy, n: int, max_guidance: float, delay: int) -> None:
    """Replace select_action with an explicit queue: execute n actions of each chunk, then predict the next chunk
    with RTC guidance toward the previous chunk's actions n..49 (normalised action space). reset() clears both."""
    from collections import deque

    import torch
    from lerobot.configs.types import RTCAttentionSchedule
    from lerobot.policies.rtc.configuration_rtc import RTCConfig

    policy.config.rtc_config = RTCConfig(enabled=True, execution_horizon=n, max_guidance_weight=max_guidance,
                                         prefix_attention_schedule=RTCAttentionSchedule.LINEAR)
    policy.init_rtc_processor()
    queue, left = deque(), [None]
    reset = policy.reset

    def rtc_reset():
        reset()
        queue.clear()
        left[0] = None

    def rtc_select_action(batch):
        if not queue:
            # RTC guidance uses autograd; run_episode wraps this call in torch.inference_mode()
            with torch.inference_mode(False):
                chunk = policy.predict_action_chunk(batch, inference_delay=delay, prev_chunk_left_over=left[0])
            queue.extend(chunk[:, i] for i in range(n))
            left[0] = chunk[:, n:]
        return queue.popleft()

    policy.reset, policy.select_action = rtc_reset, rtc_select_action


def _official_episodes(official: Path, cfg: dict, mode: str) -> list[dict]:
    """Per-episode rows from the official summaries, in the order the eval ran them."""
    rows: list[dict] = []
    perc_file = official / "perception_summary.json"
    if mode in ("perception", "both") and perc_file.exists():
        perc = json.loads(perc_file.read_text())
        variant = perc["meta"]["variant"]
        for cond in perc["meta"]["perception_profiles"]:
            for d in perc[cond]["details"]:
                rows.append({"protocol": "perception", "condition": cond, "variant": variant,
                             "instruction": perc["meta"]["instruction"], **d})
    und_file = official / "understanding_summary.json"
    if mode in ("understanding", "both") and und_file.exists():
        by_text = {text: v for v, text in (cfg.get("variants") or {}).items()}
        for d in json.loads(und_file.read_text())["episodes"]:
            rows.append({"protocol": "understanding", "condition": "clean",
                         "variant": by_text.get(d.get("instruction"), ""), **d})
    return rows


def build_episodes_csv(run_dir: Path, recorder: TrajectoryRecorder, cfg: dict, mode: str) -> int:
    rows = _official_episodes(run_dir / "official", cfg, mode)
    if len(rows) != len(recorder.calls):
        raise RuntimeError(f"{len(rows)} official episodes but {len(recorder.calls)} recorded")
    extra_cols: list[str] = []
    out_rows = []
    for row, call in zip(rows, recorder.calls):
        if row["seed"] != call["seed"] or row["instruction"] != call["instruction"]:
            raise RuntimeError(f"episode order mismatch: official {row['seed']}/{row['instruction']}"
                               f" vs recorded {call['seed']}/{call['instruction']}")
        prefix = "und" if row["protocol"] == "understanding" else "perc"
        episode_id = f"{prefix}-{row['condition']}-s{row['seed']:06d}-{row['variant']}"
        traj = run_dir / "episodes" / f"{episode_id}.npz"
        call["path"].rename(traj)
        out = {
            "episode_id": episode_id,
            "completion_time_s": round(row["episode_length"] * recorder.dt, 4),
            "traj_file": str(traj.relative_to(run_dir)),
            **{k: v for k, v in row.items() if k != "video" and not isinstance(v, (dict, list))},
            **{k: call[k] for k in ("retries", "first_trigger") if k in call},
        }
        extra_cols += [k for k in out if k not in BASE_COLUMNS and k not in extra_cols]
        out_rows.append(out)
    with open(run_dir / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=BASE_COLUMNS + extra_cols)
        writer.writeheader()
        writer.writerows(out_rows)
    return len(out_rows)


def _retry_params() -> dict:
    from tools import retry_stall as r
    return {"eps": r.EPS, "K": r.K, "backoff_steps": r.BACKOFF, "max_retries": r.MAX_RETRIES,
            "delta_scale": r.DELTA_SCALE, "p95": r.P95.tolist()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=sorted(TASK_MODULES))
    p.add_argument("--seeds", required=True, help="seed JSON from eval.select_eval_seeds")
    p.add_argument("--policy-path", default=None)
    p.add_argument("--policy-url", default=None)
    p.add_argument("--config", default=None,
                   help="task config to use instead of eval/configs/<task>.yaml "
                        "(e.g. a copy with a larger perception.n_episodes)")
    p.add_argument("--mode", choices=["perception", "understanding", "both"], default="both")
    p.add_argument("--n-action-steps", type=int, default=None,
                   help="replan every N actions instead of the checkpoint's n_action_steps "
                        "(pi0 default 50); --policy-path only")
    p.add_argument("--guidance", type=float, default=None,
                   help="contrastive instruction guidance weight w (tools/guidance.py); --policy-path only")
    p.add_argument("--guidance-swap", default="red,blue",
                   help="the two words swapped to make the negative instruction")
    p.add_argument("--guidance-window", choices=["look", "post"], default=None,
                   help="guide only the chunks that start before / at or after --guidance-split (look/cfg.py)")
    p.add_argument("--guidance-split", type=int, default=100, help="control step for --guidance-window")
    p.add_argument("--guidance-dims", type=int, default=None,
                   help="guide only the first N action dims (7 = arm, gripper unguided; look/cfg.py arm_mask)")
    p.add_argument("--target-mask", action="store_true",
                   help="T3 target view in the third image slot (tools/target_mask.py); --policy-path only")
    p.add_argument("--target-offset", action="store_true",
                   help="T3 target-minus-other slider pixel offset appended to the state (tools/target_mask.py)")
    p.add_argument("--t3-hint", choices=["keypoint", "crop"], default=None,
                   help="T3 observation hint of a dagger/train.py checkpoint (dagger/hints.py); --policy-path only")
    p.add_argument("--t3-crop", type=int, default=None, help="crop size for --t3-hint crop (default dagger.hints.CROP)")
    p.add_argument("--swap-word-at", type=int, default=None,
                   help="diagnostic: swap red <-> blue in the instruction from this control step on (tools/swap_word.py)")
    p.add_argument("--latch-gripper", action="store_true",
                   help="diagnostic: keep the gripper closed once the policy closes it (dagger/latch.py)")
    p.add_argument("--rtc", action="store_true",
                   help="real-time chunking at inference (lerobot.policies.rtc); --policy-path only")
    p.add_argument("--rtc-max-guidance", type=float, default=10.0, help="RTC max_guidance_weight")
    p.add_argument("--rtc-delay", type=int, default=0, help="RTC inference_delay (actions)")
    p.add_argument("--retry-on-stall", action="store_true",
                   help="back off toward the first joint configuration when the arm stalls (tools/retry_stall.py)")
    p.add_argument("--blend", type=int, default=None,
                   help="cross-fade the first K arm actions of each new chunk with the previous chunk "
                        "(final_study/blending.py); --policy-path only")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--note", default="", help="free-text note stored in run.json")
    args, passthrough = p.parse_known_args()
    if (args.guidance_window or args.guidance_dims is not None) and args.guidance is None:
        p.error("--guidance-window / --guidance-dims need --guidance")
    if bool(args.policy_path) == bool(args.policy_url):
        raise SystemExit("pass exactly one of --policy-path / --policy-url")

    from utils.eval_common import load_task_config

    config_path = (Path(args.config).resolve() if args.config
                   else _REPO / "eval" / "configs" / f"{args.task}.yaml")
    cfg = load_task_config(str(config_path))
    lora_base = None
    if args.policy_path:
        from dagger.lora import adapter_base, check_policy_dir, is_adapter
        problem = check_policy_dir(args.policy_path)
        if problem:
            raise SystemExit(problem)
        if is_adapter(args.policy_path):
            lora_base = str(adapter_base(args.policy_path))
    started = datetime.now(timezone.utc)
    stamp = started.astimezone().strftime("%Y-%m-%d_%H%M%S")
    for k in range(1, 100):  # two evaluations started in the same second get _2, _3, ...
        run_dir = _REPO / args.runs_dir / (stamp if k == 1 else f"{stamp}_{k}")
        try:
            run_dir.mkdir(parents=True)
            break
        except FileExistsError:
            continue
    (run_dir / "episodes").mkdir()
    shutil.copy(config_path, run_dir / "config.yaml")
    shutil.copy(args.seeds, run_dir / "seeds.json")

    run_info = {
        "status": "running",
        "task_id": args.task,
        "mode": args.mode,
        "policy": {"path": args.policy_path, "url": args.policy_url, "lora_base": lora_base},
        "config_file": str(config_path),
        "n_action_steps": args.n_action_steps,
        "guidance": args.guidance, "guidance_swap": args.guidance_swap if args.guidance is not None else None,
        "target_mask": args.target_mask, "target_offset": args.target_offset,
        "t3_hint": args.t3_hint, "t3_crop": args.t3_crop, "latch_gripper": args.latch_gripper, "swap_word_at": args.swap_word_at,
        "guidance_window": args.guidance_window, "guidance_split": args.guidance_split if args.guidance_window else None,
        "guidance_dims": args.guidance_dims,
        "rtc": args.rtc, "rtc_max_guidance": args.rtc_max_guidance if args.rtc else None,
        "rtc_delay": args.rtc_delay if args.rtc else None,
        "blend": args.blend,
        "render_backend": os.environ.get("EVAL_RENDER_BACKEND") or "default (gpu)",
        "seeds_file": str(args.seeds),
        "eval_passthrough_args": passthrough,
        "command": " ".join([sys.executable, *sys.argv]),
        "git": _git_info(),
        "note": args.note,
        **({"retry_on_stall": _retry_params()} if args.retry_on_stall else {}),
        "started_utc": started.isoformat(timespec="seconds"),
    }
    _write_json(run_dir / "run.json", run_info)
    print(f"[run_eval] run folder: {run_dir}")

    module = importlib.import_module(TASK_MODULES[args.task])
    recorder = TrajectoryRecorder(module.run_episode, run_dir / "episodes", slider_qpos=args.swap_word_at is not None)
    module.run_episode = recorder
    if lora_base:  # unmerged LoRA on its base model (dagger/lora.py)
        from dagger.lora import load_lora_pi0
        module.load_pi0_policy = load_lora_pi0
    if (args.n_action_steps is not None or args.guidance is not None or args.target_mask or args.target_offset
            or args.t3_hint or args.latch_gripper or args.swap_word_at is not None or args.rtc
            or args.retry_on_stall or args.blend is not None):
        if not args.policy_path:
            raise SystemExit("--n-action-steps / --guidance / --target-mask / --target-offset / --t3-hint / "
                             "--latch-gripper / --swap-word-at / --rtc / --retry-on-stall / --blend need --policy-path")
        load = module.load_pi0_policy

        def load_with_overrides(*a, **kw):
            policy, pre, post = load(*a, **kw)
            if args.n_action_steps is not None:
                policy.config.n_action_steps = args.n_action_steps
                policy.reset()  # rebuild the action queue with the new length
            if args.rtc:
                enable_rtc(policy, args.n_action_steps or 25, args.rtc_max_guidance, args.rtc_delay)
            if args.guidance is not None:
                from tools.guidance import enable_guidance
                if args.guidance_dims is not None:
                    from look.cfg import arm_mask
                    arm_mask(policy, args.guidance_dims)
                enable_guidance(policy, pre, args.guidance, tuple(args.guidance_swap.split(",")))
                if args.guidance_window:
                    from look.cfg import window_guidance
                    window_guidance(policy, args.guidance_window, args.guidance_split)
            if args.target_mask or args.target_offset:
                from tools.target_mask import enable_target_mask
                enable_target_mask(policy, view=args.target_mask, offset=args.target_offset)
            if args.t3_hint:
                from dagger.hints import CROP, enable_hint
                enable_hint(policy, args.t3_hint, args.t3_crop or CROP)
            if args.latch_gripper:
                from dagger.latch import enable_latch
                post = enable_latch(policy, post)
            if args.swap_word_at is not None:
                from tools.swap_word import enable_swap
                pre = enable_swap(policy, pre, args.swap_word_at)
            if args.blend is not None:
                from final_study.blending import enable_blending
                enable_blending(policy, args.blend)
            if args.retry_on_stall:  # last, so its reset wraps the reset that n_action_steps rebuilt
                from tools.retry_stall import enable_retry
                recorder.retry, pre, post = enable_retry(policy, pre, post)
            return policy, pre, post

        module.load_pi0_policy = load_with_overrides

    policy_args = (["--policy-path", args.policy_path] if args.policy_path
                   else ["--policy-url", args.policy_url])
    sys.argv = [module.__file__, "--config", str(config_path), "--seeds", str(args.seeds),
                "--mode", args.mode, "--record-dir", str(run_dir / "official"),
                *policy_args, *passthrough]
    try:
        module.main()
        from utils.eval_report import build_report, _load
        report = build_report(
            task_id=args.task,
            perception=_load(str(run_dir / "official" / "perception_summary.json")),
            understanding=_load(str(run_dir / "official" / "understanding_summary.json")),
        )
        _write_json(run_dir / "official" / "metafine_report.json", report)
        n = build_episodes_csv(run_dir, recorder, cfg, args.mode)
        run_info.update(status="done", n_episodes=n, dt=recorder.dt,
                        metrics=report.get("metrics"))
    except BaseException as exc:
        run_info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        run_info["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _write_json(run_dir / "run.json", run_info)
    print(f"[run_eval] {run_info['n_episodes']} episodes -> {run_dir / 'episodes.csv'}")
    try:
        from tools.make_report import make_report
        print(f"[run_eval] report -> {make_report([run_dir], run_dir / 'report.pdf')}")
    except Exception as exc:  # the run itself is complete; a report bug must not hide that
        print(f"[run_eval] report failed ({type(exc).__name__}: {exc}); "
              f"rerun: python tools/make_report.py {run_dir}")


if __name__ == "__main__":
    # Same as the official eval scripts: avoid OpenBLAS / Vulkan thread fights.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
