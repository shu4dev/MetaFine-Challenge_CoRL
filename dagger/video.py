#!/usr/bin/env python3
"""Engineering videos of T3 episodes.

Layout (1280 x 720, 20 fps = real time):
  left   a third-person camera looking at the robot and the switch (added for the video; not seen by the policy)
  right  the policy's base camera (with the two slider positions marked), its wrist camera, a zoom on the
         sliders cut from the base camera, a state panel (instruction, step and replanning, how far each slider
         has moved against the 40 % success threshold, target contact, hold count, TCP distances, gripper) and a
         timeline of the TCP distance to the instructed and the other slider. The last frame repeats with the
         outcome.

  replay  re-simulate episodes of a tools/run_eval.py run from their recorded actions: exactly the evaluated
          episodes, no policy or GPU model needed. Checked against the recorded joint positions and outcome.
      python dagger/video.py --replay runs/<ts> --pick right,right,wrong,both,none --label bckp --out DIR
      python dagger/video.py --replay runs/<ts> --episodes DIR/episodes.txt --label b0 --out DIR2
  live    run a policy (and its hint) like dagger/rollout.py; torch seed per episode = torch_seed*1000003 + scene
      python dagger/video.py --policy <model dir> --hint keypoint --episodes 140891:red 596853:blue --out DIR

--pick takes outcomes (right, wrong, both, none, any), one episode each, distinct scenes; the chosen episodes are
written to <out>/episodes.txt, so another model's run can be filmed on the same scenes and instructions.
A replay is exact only up to small physics differences (fresh env vs the evaluation's reused one, ~1e-4 rad):
an episode whose slider ends right at the 40 % threshold can replay to another outcome. With --pick such
episodes are skipped for the next one of the same outcome; with --episodes they are kept and named *_differs.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

W, H, MAIN = 1280, 720, 720
PANEL = 280
FPS = 20
EYE, LOOK = [0.6, -1.0, 1.0], [-0.25, 0.0, 0.2]    # third-person camera: high, front-right of the robot
COL = {"red": (225, 60, 60), "blue": (70, 120, 235)}
BG, FG, DIM = (18, 20, 24), (235, 235, 235), (140, 145, 150)
OUTCOME_COL = {"right": (80, 200, 120), "wrong": (230, 80, 80), "both": (235, 180, 60), "none": (150, 150, 150)}


def font(size: int):
    from PIL import ImageFont

    for f in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _img(x) -> np.ndarray:
    a = _np(x)
    a = a.reshape(a.shape[-3:])
    return a if a.dtype == np.uint8 else np.clip(a * (255 if a.max() <= 1.0 else 1), 0, 255).astype(np.uint8)


def make_env(colour: str):
    from mani_skill.utils import sapien_utils

    from eval.eval_toggle_switch import _make_env, _variant_extra
    from utils.eval_common import build_base_env_kwargs, load_task_config

    cfg = load_task_config(REPO / "eval/configs/toggle_switch_table.yaml")
    kw = build_base_env_kwargs(cfg, extra=_variant_extra(cfg, colour))
    pose = _np(sapien_utils.look_at(EYE, LOOK).raw_pose).reshape(-1).tolist()
    kw["human_render_camera_configs"] = {**kw.get("human_render_camera_configs", {}),
                                         "render_camera": {"pose": pose, "width": MAIN, "height": MAIN, "fov": 0.9}}
    return _make_env(kw), cfg


class Probe:
    """Simulator state for the panel: slider strokes, contact, hold, TCP distances, gripper."""

    def __init__(self, base, colour: str):
        from dagger.rollout import slider_points

        self.base, self.colour = base, colour
        self.other = "blue" if colour == "red" else "red"
        self.points = slider_points(base)
        joints = base.target_object.get_active_joints()
        self.jid = {c: int(base._LINK_TO_JOINT_ID[base.scene_builder.switch_color[c]]) for c in COL}
        self.stroke = {c: float(_np(joints[j].get_limits()).reshape(-1, 2)[0, 1] - _np(joints[j].get_limits()).reshape(-1, 2)[0, 0])
                       for c, j in self.jid.items()}
        self.init = _np(getattr(base, "init_qpos", base.target_object.get_qpos())).reshape(-1).copy()

    def read(self, info: dict) -> dict:
        q = _np(self.base.target_object.get_qpos()).reshape(-1)
        tcp = _np(self.base.agent.tcp.pose.p).reshape(-1)[:3]
        rq = _np(self.base.agent.robot.get_qpos()).reshape(-1)

        def flag(k):
            v = info.get(k, False)
            return bool(_np(v).reshape(-1)[0]) if np.size(_np(v)) else False

        return {"frac": {c: abs(q[j] - self.init[j]) / self.stroke[c] for c, j in self.jid.items()},
                "toggled": {c: flag(f"{c}_toggled") for c in COL}, "contact": flag("had_contact"),
                "hold": int(_np(info.get("toggle_hold_count", 0)).reshape(-1)[0]), "success": flag("success"),
                "d_target": float(np.linalg.norm(tcp - self.points[self.colour])) * 100,
                "d_other": float(np.linalg.norm(tcp - self.points[self.other])) * 100,
                "grip": float(rq[7] + rq[8]) * 100}


def outcome_of(s: dict, colour: str) -> str:
    t, o = s["toggled"][colour], s["toggled"]["blue" if colour == "red" else "red"]
    return "both" if t and o else "right" if t else "wrong" if o else "none"


def compose(main, base_rgb, wrist_rgb, scene, s, hist, t, meta, banner=None):
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (W, H), BG)
    canvas.paste(Image.fromarray(main).resize((MAIN, MAIN)), (0, 0))
    d = ImageDraw.Draw(canvas)
    f_big, f, f_small = font(26), font(17), font(13)
    colour, other = meta["colour"], ("blue" if meta["colour"] == "red" else "red")

    # base camera with the slider positions, wrist camera, zoom
    b = Image.fromarray(base_rgb).resize((PANEL, PANEL))
    bd = ImageDraw.Draw(b)
    if scene:
        k = PANEL / scene["size"][0]
        for c, (x, y), r in ((colour, scene["target"], 7), (other, scene["other"], 4)):
            bd.ellipse([x * k - r, y * k - r, x * k + r, y * k + r], outline=COL[c], width=2)
    canvas.paste(b, (MAIN, 0))
    canvas.paste(Image.fromarray(wrist_rgb).resize((PANEL, PANEL)), (MAIN + PANEL, 0))
    if scene:
        cx = (scene["target"][0] + scene["other"][0]) / 2
        cy = (scene["target"][1] + scene["other"][1]) / 2
    else:
        cx = cy = base_rgb.shape[0] / 2
    c0 = 32
    x0, y0 = int(np.clip(cx - c0, 0, base_rgb.shape[1] - 2 * c0)), int(np.clip(cy - c0, 0, base_rgb.shape[0] - 2 * c0))
    canvas.paste(Image.fromarray(base_rgb[y0:y0 + 2 * c0, x0:x0 + 2 * c0]).resize((PANEL, PANEL), Image.NEAREST),
                 (MAIN, PANEL))
    for (x, y, label) in ((MAIN + 6, 4, "base camera (policy input)"), (MAIN + PANEL + 6, 4, "wrist camera"),
                          (MAIN + 6, PANEL + 4, "sliders, base camera x4.4"), (8, 8, "third-person view (video only)")):
        d.text((x, y), label, fill=FG, font=f_small, stroke_width=2, stroke_fill=(0, 0, 0))

    # state panel
    px, py = MAIN + PANEL + 10, PANEL + 6
    d.text((px, py), meta["label"], fill=FG, font=f)
    d.text((px, py + 22), f"scene {meta['seed']}   {meta['mode']}", fill=DIM, font=f_small)
    d.text((px, py + 40), "Toggle the", fill=FG, font=f)
    d.text((px + d.textlength("Toggle the ", font=f), py + 40), colour, fill=COL[colour], font=f)
    replan = "  replan" if t % 25 == 0 else ""
    d.text((px, py + 64), f"step {t:3d}/300{replan}", fill=(255, 210, 90) if replan else FG, font=f)
    for i, c in enumerate((colour, other)):
        yy = py + 92 + 26 * i
        frac = s["frac"][c]
        d.text((px, yy), f"{c:<4}", fill=COL[c], font=f_small)
        bx0, bx1 = px + 40, px + 200
        d.rectangle([bx0, yy + 2, bx1, yy + 14], outline=DIM)
        d.rectangle([bx0, yy + 2, bx0 + int(min(frac, 1) * (bx1 - bx0)), yy + 14], fill=COL[c])
        tx = bx0 + int(0.4 * (bx1 - bx0))
        d.line([tx, yy, tx, yy + 16], fill=FG, width=2)
        d.text((bx1 + 6, yy), f"{100 * frac:3.0f}%", fill=FG, font=f_small)
    d.text((px, py + 146), f"contact {'yes' if s['contact'] else 'no '}   hold {s['hold']:2d}/20", fill=FG, font=f_small)
    d.text((px, py + 166), f"TCP to {colour} {s['d_target']:4.1f} cm", fill=COL[colour], font=f_small)
    d.text((px, py + 184), f"TCP to {other} {s['d_other']:4.1f} cm", fill=COL[other], font=f_small)
    d.text((px, py + 202), f"gripper {s['grip']:4.1f} cm", fill=FG, font=f_small)
    d.text((px, py + 222), f"hint: {meta['hint']}", fill=DIM, font=f_small)
    if s["success"]:
        d.text((px, py + 244), "SUCCESS", fill=OUTCOME_COL["right"], font=f)

    # timeline of the TCP distances
    tx0, ty0, tw, th = MAIN + 10, 2 * PANEL + 18, W - MAIN - 20, H - 2 * PANEL - 30
    d.rectangle([tx0, ty0, tx0 + tw, ty0 + th], outline=(60, 60, 66))
    d.text((tx0 + 4, ty0 - 15), "TCP distance to the sliders, 0-15 cm over 300 steps (ticks: replanning)",
           fill=DIM, font=f_small)
    for k in range(0, 301, 25):
        xx = tx0 + k / 300 * tw
        d.line([xx, ty0 + th - 4, xx, ty0 + th], fill=(90, 90, 96))
    for key, c in (("d_other", other), ("d_target", colour)):
        pts = [(tx0 + i / 300 * tw, ty0 + th - min(v, 15) / 15 * th) for i, v in enumerate(hist[key])]
        if len(pts) > 1:
            d.line(pts, fill=COL[c], width=2)
    xx = tx0 + t / 300 * tw
    d.line([xx, ty0, xx, ty0 + th], fill=(200, 200, 200))

    if banner:
        text, colr = banner
        bw = d.textlength(text, font=f_big) + 40
        d.rectangle([MAIN / 2 - bw / 2, MAIN - 70, MAIN / 2 + bw / 2, MAIN - 26], fill=(0, 0, 0))
        d.text((MAIN / 2 - bw / 2 + 20, MAIN - 64), text, fill=colr, font=f_big)
    return np.asarray(canvas)


def film(env, colour: str, seed: int, meta: dict, actions=None, policy=None, pre=None, post=None, cfg=None,
         ref_qpos=None, max_steps: int = 300):
    """Run one episode (replayed actions or the policy), return frames, outcome, success, max joint deviation."""
    import torch

    from dagger.hints import scene_info
    from utils.eval_common import _extract_success, adapt_action, maniskill_obs_to_batch

    obs, info = env.reset(seed=int(seed))
    base = env.unwrapped
    if policy is not None:
        policy.reset()
    probe = Probe(base, colour)
    base0 = _img(obs["sensor_data"]["base_camera"]["rgb"])
    scene = scene_info(base0, colour)
    hist = {"d_target": [], "d_other": []}
    frames, dev, s = [], 0.0, None
    env_dim = int(np.prod(env.action_space.shape))
    n = len(actions) if actions is not None else max_steps
    for t in range(n):
        if actions is not None:
            act = np.asarray(actions[t], np.float32)
        else:
            batch = pre(maniskill_obs_to_batch(obs, cfg["variants"][colour]))
            with torch.inference_mode():
                a = policy.select_action(batch)
            act = adapt_action(np.atleast_2d(np.asarray(post(a), dtype=np.float32)), env_dim, 0.0)[0]
        obs, _r, _te, _tr, info = env.step(act)
        if ref_qpos is not None and t < len(ref_qpos):
            dev = max(dev, float(np.abs(_np(base.agent.robot.get_qpos()).reshape(-1) - ref_qpos[t]).max()))
        s = probe.read(info)
        hist["d_target"].append(s["d_target"])
        hist["d_other"].append(s["d_other"])
        frames.append(compose(_img(env.render()), _img(obs["sensor_data"]["base_camera"]["rgb"]),
                              _img(obs["sensor_data"]["hand_camera"]["rgb"]), scene, s, hist, t + 1, meta))
        if actions is None and _extract_success(info):
            break
    final = base.evaluate()
    s_final = {**s, "toggled": {c: bool(_np(final[f"{c}_toggled"]).reshape(-1)[0]) for c in COL}}
    out = outcome_of(s_final, colour)
    success = bool(s["success"]) or bool(_np(final["success"]).reshape(-1)[0])
    text = f"{out.upper()}" + ("  -  success" if success else "  -  no success")
    if out == "both":
        text += " (counts: the other slider is not checked)"
    last = compose(_img(env.render()), _img(obs["sensor_data"]["base_camera"]["rgb"]),
                   _img(obs["sensor_data"]["hand_camera"]["rgb"]), scene, s, hist, len(frames), meta,
                   banner=(text, OUTCOME_COL[out]))
    frames += [last] * (FPS * 2)
    return frames, out, success, dev


def candidates(run: Path, want: str, seed: int = 0) -> list[tuple[int, str]]:
    """Episodes of the run with the wanted outcome, in a fixed random order."""
    from dagger.analyze import load

    e = load(run).reset_index()
    e = e.iloc[np.random.default_rng(seed).permutation(len(e))]
    rows = e if want == "any" else e[e.outcome == want]
    return [(int(r.seed), str(r.variant)) for r in rows.itertuples()]


def parse_episodes(items: list[str]) -> list[tuple[int, str]]:
    if len(items) == 1 and Path(items[0]).is_file():
        items = Path(items[0]).read_text().split()
    out = []
    for it in items:
        s, _, c = it.partition(":")
        assert c in COL, f"expected seed:red|blue, got {it!r}"
        out.append((int(s), c))
    return out


def main() -> None:
    import imageio

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--replay", type=Path, help="tools/run_eval.py run folder")
    src.add_argument("--policy", help="model folder (merged model or LoRA checkpoint)")
    p.add_argument("--hint", choices=("none", "keypoint", "crop"), default="none", help="--policy only")
    p.add_argument("--pick", default=None, help="outcomes to film from the run, e.g. right,right,wrong,both,none")
    p.add_argument("--episodes", nargs="+", default=None, help="seed:colour ... or a file of them")
    p.add_argument("--label", default=None, help="model name shown in the video")
    p.add_argument("--torch-seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    if args.episodes:
        plan = [[ep] for ep in parse_episodes(args.episodes)]
    elif args.replay and args.pick:
        plan = [candidates(args.replay, want) for want in args.pick.split(",")]
    else:
        raise SystemExit("give --episodes, or --pick with --replay")
    args.out.mkdir(parents=True, exist_ok=True)

    policy = pre = post = None
    hint = args.hint
    if args.replay:
        import json

        import pandas as pd

        e = pd.read_csv(args.replay / "episodes.csv")
        e = e[e.protocol == "understanding"].set_index(["seed", "variant"])
        rj = json.loads((args.replay / "run.json").read_text())
        hint = rj.get("t3_hint") or "none"
        parts = Path(str((rj.get("policy") or {}).get("path") or args.replay)).parts
        label = args.label or (parts[-4] if len(parts) >= 4 else parts[-1])
    else:
        import torch

        from dagger.hints import CROP, enable_hint
        from dagger.lora import load_policy

        policy, pre, post = load_policy(args.policy)
        policy.config.n_action_steps = 25
        policy.reset()
        enable_hint(policy, hint, CROP)
        parts = Path(args.policy).parts
        label = args.label or (parts[-4] if len(parts) >= 4 else parts[-1])

    envs: dict = {}
    done: list[tuple[int, str]] = []
    tried: set[tuple[int, str]] = set()
    try:
        for options in plan:
            explicit = len(options) == 1 and args.episodes
            for seed, colour in [o for o in options if o[0] not in {s for s, _ in done} and o not in tried][:8]:
                tried.add((seed, colour))
                if colour not in envs:
                    envs[colour] = make_env(colour)
                env, cfg = envs[colour]
                meta = {"label": label, "seed": seed, "colour": colour, "hint": hint,
                        "mode": "eval replay" if args.replay else f"live, seed {args.torch_seed}"}
                if args.replay:
                    row = e.loc[(seed, colour)]
                    z = np.load(args.replay / row.traj_file)
                    frames, out, success, dev = film(env, colour, seed, meta, actions=z["action"], ref_qpos=z["qpos"])
                    rec = str(row.toggled)
                    rec_out = "both" if rec == "both" else "right" if rec == colour else "none" if rec == "none" else "wrong"
                    same = rec_out == out and bool(row.success) == success
                    check = f"recorded {rec_out} / success {bool(row.success)}; max joint deviation {dev:.1e} rad"
                    if not same and not explicit:
                        print(f"[video] {seed}:{colour} replays to {out} ({check}); trying another episode", flush=True)
                        continue
                else:
                    torch.manual_seed(args.torch_seed * 1000003 + seed)
                    frames, out, success, dev = film(env, colour, seed, meta, policy=policy, pre=pre, post=post, cfg=cfg)
                    check, same = "live", True
                path = args.out / f"{label}_{seed}_{colour}_{out}{'' if same else '_differs'}.mp4"
                imageio.mimwrite(path, frames, fps=FPS, quality=8, macro_block_size=8)
                done.append((seed, colour))
                print(f"[video] {path}: {out}, success {success} ({check})", flush=True)
                break
            else:
                print(f"[video] nothing filmed for {options[:1]}...", flush=True)
    finally:
        for env, _ in envs.values():
            env.close()
    (args.out / "episodes.txt").write_text("".join(f"{s}:{c}\n" for s, c in done))


if __name__ == "__main__":
    main()
