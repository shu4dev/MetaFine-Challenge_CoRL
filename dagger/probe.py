#!/usr/bin/env python3
"""Where does "red" / "blue" get lost inside pi0?  Linear probes along the path vision -> language model -> actions.

  extract  run each model once per scene and instruction on the FIRST frame of held-out scenes (dev, and the
           test scenes of dagger/make_test_seeds.py if given) and keep, per sample:
             vision      SigLIP tokens of the base image (the 14 px patch holding the two sliders, its 3x3
                         neighbourhood, the image mean) and the wrist image mean - what Gemma receives
             language    Gemma 2B hidden states (input embedding and the outputs of layers 0..17) at the slider
                         patch token, the colour-word token and the mean of the instruction tokens
             actions     the first 25 steps of the action chunk (normalised), with a fixed noise per scene
      python dagger/probe.py extract b0=<model dir>:none t3_bckp=<model dir>:keypoint ... \\
          --seeds eval/seeds/dev/toggle_switch_table_100.json [dagger/jobs/test_seeds_200.json] --out DIR
  report   probes and effect sizes from those features
      python dagger/probe.py report DIR

Questions and how the report answers them (accuracy of a ridge-regression linear probe, 5-fold cross-
validation with scenes never split between training and test folds, regularisation chosen by an inner CV):

  1 vision: does the image representation say on which side the RED slider is?   label red_left from the
    vision features. The two sliders are ~8 px apart at 512 px, ~3.5 px at pi0's 224 px input: both sit in
    one or two 14 px patches. Chance is the majority rate.
  2 grounding: does the representation say on which side the INSTRUCTED slider is?   label target_left
    (= red_left for "red", the opposite for "blue"). Every scene appears with both instructions and opposite
    labels, so image features alone cannot beat 50 % (shown as a control); a language-model layer can only
    if it has combined the word with the slider positions.
  3 actions: does the action chunk move toward the instructed side?   label target_left from the actions.
  4 effects: action change from swapping the colour word, relative to the change from a different noise
    sample; for keypoint models also from swapping the keypoint (pointing at the other slider) under the
    same word, and a cue-conflict test: the action probe of 3, applied to word/keypoint conflicts, says
    which of the two the actions follow.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

LAYERS = tuple(range(18))            # Gemma 2B decoder layers whose outputs are kept
REPORT_LAYERS = ("emb", 0, 3, 6, 9, 12, 15, 17)
PATCH, RES = 14, 224                 # SigLIP So400m/14 at 224 px: 16 x 16 patches
GRID = RES // PATCH
N_IMG_TOK = GRID * GRID
STEPS = 25                           # what the evaluation executes before replanning: the "early" window
CHUNK = 50                           # pi0's full action chunk is kept; "late" = steps 25-50 of it
RED_TOK, BLUE_TOK = 3118, 3868       # PaliGemma ids of " red" / " blue" (tools/target_mask.py)
BASE_KEY = "observation.images.base_0_rgb"
WRIST_KEY = "observation.images.left_wrist_0_rgb"
TASK = {"red": "Toggle the red switch on the table", "blue": "Toggle the blue switch on the table"}
MIN_DX = 2.0                         # px: scenes whose sliders are closer in x than this are left out


# --------------------------------------------------------------------------- scenes

def render_scenes(seed_files: list[Path], out: Path) -> dict[str, np.ndarray]:
    """First base / wrist frames, robot state and slider pixels of every scene; cached in out/scenes.npz."""
    cache = out / "scenes.npz"
    if cache.exists():
        return dict(np.load(cache))
    from mani_skill.utils import common

    from dagger.hints import scene_info
    from eval.eval_toggle_switch import _make_env, _variant_extra
    from utils.eval_common import build_base_env_kwargs, load_task_config

    cfg = load_task_config(REPO / "eval/configs/toggle_switch_table.yaml")
    seeds: list[int] = []
    for f in seed_files:
        seeds += [int(s) for s in json.loads(Path(f).read_text())["seeds"]]
    seeds = list(dict.fromkeys(seeds))

    def frames(obs):
        out_ = []
        for cam in ("base_camera", "hand_camera"):
            x = np.asarray(common.to_numpy(obs["sensor_data"][cam]["rgb"]), np.uint8)
            out_.append(x.reshape(x.shape[-3:]))
        return out_

    envs = {c: _make_env(build_base_env_kwargs(cfg, extra=_variant_extra(cfg, c))) for c in ("red", "blue")}
    keep: dict[str, list] = {k: [] for k in ("seed", "base", "hand", "state", "red_px", "blue_px")}
    try:
        for i, s in enumerate(seeds):
            obs, _ = envs["red"].reset(seed=s)
            base, hand = frames(obs)
            if i < 3:  # the instruction only changes the success check, not the scene: verify once
                ob2, _ = envs["blue"].reset(seed=s)
                b2, h2 = frames(ob2)
                assert np.array_equal(base, b2) and np.array_equal(hand, h2), f"scene {s} differs between colours"
            info = scene_info(base, "red")
            if info is None:
                print(f"[probe] scene {s}: sliders not found, skipped", flush=True)
                continue
            keep["seed"].append(s)
            keep["base"].append(base)
            keep["hand"].append(hand)
            keep["state"].append(np.asarray(common.to_numpy(obs["agent"]["qpos"]), np.float32).reshape(-1))
            keep["red_px"].append(info["target"])
            keep["blue_px"].append(info["other"])
    finally:
        for e in envs.values():
            e.close()
    arrays = {k: np.asarray(v) for k, v in keep.items()}
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **arrays)
    print(f"[probe] {len(arrays['seed'])} scenes rendered -> {cache}", flush=True)
    return arrays


def patch_index(red_px, blue_px, size: int = 512) -> tuple[int, int]:
    mx, my = (red_px[0] + blue_px[0]) / 2, (red_px[1] + blue_px[1]) / 2
    col = int(np.clip(mx * RES / size // PATCH, 0, GRID - 1))
    row = int(np.clip(my * RES / size // PATCH, 0, GRID - 1))
    return row, col


# --------------------------------------------------------------------------- features

def capture(policy, batch: dict, noise, row: int, col: int) -> dict[str, np.ndarray]:
    """One instrumented pi0 inference: vision tokens, Gemma 2B hidden states at chosen tokens, action chunk."""
    import torch
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    model = policy.model
    images, img_masks = policy._preprocess_images(batch)
    tokens, tmask = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    state = policy.prepare_state(batch)
    lm = model.paligemma_with_expert.paligemma.language_model
    assert len(lm.layers) == len(LAYERS), len(lm.layers)
    hidden: dict[int, torch.Tensor] = {}

    def hook(i):
        def f(_module, _inputs, out):
            if i not in hidden:  # the prefix pass is the only call into the PaliGemma layers
                hidden[i] = (out[0] if isinstance(out, tuple) else out).detach()
        return f

    handles = [lm.layers[i].register_forward_hook(hook(i)) for i in LAYERS]
    try:
        with torch.inference_mode():
            prefix, _, _ = model.embed_prefix(images, img_masks, tokens, tmask)
            actions = model.sample_actions(images, img_masks, tokens, tmask, state, noise=noise)
    finally:
        for h in handles:
            h.remove()

    present = [k for k in policy.config.image_features if k in batch]
    b0, w0 = present.index(BASE_KEY) * N_IMG_TOK, present.index(WRIST_KEY) * N_IMG_TOK
    lang0 = len(images) * N_IMG_TOK
    assert prefix.shape[1] == lang0 + tokens.shape[1], (prefix.shape, lang0, tokens.shape)
    word = (tokens[0] == RED_TOK) | (tokens[0] == BLUE_TOK)
    assert int(word.sum()) == 1, "instruction must hold exactly one colour word"
    w_idx = lang0 + int(word.nonzero()[0, 0])
    valid = tmask[0].bool()
    patch = b0 + row * GRID + col
    area = [b0 + r * GRID + c for r in range(max(0, row - 1), min(GRID, row + 2))
            for c in range(max(0, col - 1), min(GRID, col + 2))]

    def f32(x):
        return x.float().cpu().numpy()

    feats = {"vis_patch": f32(prefix[0, patch]), "vis_area": f32(prefix[0, area].mean(0)),
             "vis_mean": f32(prefix[0, b0:b0 + N_IMG_TOK].mean(0)),
             "wrist_mean": f32(prefix[0, w0:w0 + N_IMG_TOK].mean(0)),
             "actions": f32(actions[0, :CHUNK, :8])}
    seqs = {"emb": prefix[0], **{i: hidden[i][0] for i in LAYERS}}
    for name, h in seqs.items():
        feats[f"L{name}_patch"] = f32(h[patch])
        feats[f"L{name}_word"] = f32(h[w_idx])
        feats[f"L{name}_lang"] = f32(h[lang0:][valid].mean(0))
    return feats


def extract(models: list[str], seed_files: list[Path], out: Path) -> None:
    import torch

    from dagger.hints import CROP, apply_hint, crop_centre, keypoint, scene_info
    from dagger.lora import load_policy
    from utils.eval_common import build_pi0_batch

    sc = render_scenes(seed_files, out)
    for spec in models:
        name, _, rest = spec.partition("=")
        path, _, hint = rest.rpartition(":")
        if not path or hint not in ("none", "keypoint", "crop"):
            raise SystemExit(f"expected name=<model dir>:<none|keypoint|crop>, got {spec!r}")
        target = out / f"{name}.npz"
        if target.exists():
            print(f"[probe] {name}: {target} exists, skipped", flush=True)
            continue
        policy, pre, _post = load_policy(path)
        device = next(policy.parameters()).device
        variants = [("ok", "red"), ("ok", "blue"), ("noise2", "red")]
        if hint == "keypoint":
            variants += [("kpswap", "red"), ("kpswap", "blue")]   # word as given, keypoint at the other slider
        rows: dict[str, list] = {}
        meta: dict[str, list] = {"scene": [], "colour": [], "variant": [], "red_left": [], "dx": []}
        for i, seed in enumerate(sc["seed"]):
            red_px, blue_px = sc["red_px"][i], sc["blue_px"][i]
            row, col = patch_index(red_px, blue_px)
            gen = torch.Generator().manual_seed(int(seed))
            noise1 = torch.randn((1, policy.config.chunk_size, policy.config.max_action_dim), generator=gen)
            noise2 = torch.randn(noise1.shape, generator=gen)
            for variant, colour in variants:
                batch = pre(build_pi0_batch(sc["state"][i][None], {"base_camera": sc["base"][i],
                                                              "hand_camera": sc["hand"][i]}, TASK[colour]))
                if hint != "none":
                    hint_colour = colour if variant != "kpswap" else ("blue" if colour == "red" else "red")
                    info = scene_info(sc["base"][i], hint_colour)
                    batch = apply_hint(batch, hint, torch.from_numpy(keypoint(info))[None],
                                       torch.from_numpy(crop_centre(info))[None], CROP)
                noise = (noise2 if variant == "noise2" else noise1).to(device)
                for k, v in capture(policy, batch, noise, row, col).items():
                    rows.setdefault(k, []).append(v.astype(np.float16 if k != "actions" else np.float32))
                meta["scene"].append(int(seed))
                meta["colour"].append(colour)
                meta["variant"].append(variant)
                meta["red_left"].append(bool(red_px[0] < blue_px[0]))
                meta["dx"].append(float(abs(red_px[0] - blue_px[0])))
            if (i + 1) % 50 == 0:
                print(f"[probe] {name}: {i + 1}/{len(sc['seed'])} scenes", flush=True)
        np.savez_compressed(target, **{k: np.stack(v) for k, v in rows.items()},
                            **{k: np.asarray(v) for k, v in meta.items()}, hint=hint, model=path)
        print(f"[probe] {name}: {len(meta['scene'])} samples -> {target}", flush=True)
        del policy
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- probes

def _split(groups: np.ndarray, k: int, seed: int) -> list[np.ndarray]:
    uniq = np.random.default_rng(seed).permutation(np.unique(groups))
    return [np.isin(groups, f) for f in np.array_split(uniq, k)]


def _fit(X: np.ndarray, y: np.ndarray, lam: float):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    K = Xs @ Xs.T
    alpha = np.linalg.solve(K + lam * np.trace(K) / len(K) * np.eye(len(K)), y - y.mean())
    return mu, sd, Xs.T @ alpha, y.mean()


def _acc(model, X: np.ndarray, y: np.ndarray) -> float:
    mu, sd, w, b = model
    return float((np.sign((X - mu) / sd @ w + b) == y).mean())


def probe(X: np.ndarray, y: np.ndarray, groups: np.ndarray, k: int = 5, seed: int = 0,
          lambdas=(1e-3, 1e-2, 1e-1, 1.0, 10.0)) -> tuple[float, float]:
    """Cross-validated accuracy of a ridge-regression linear probe (labels +-1), folds by scene."""
    X = X.astype(np.float64)
    accs = []
    for test in _split(groups, k, seed):
        tr = ~test
        inner = _split(groups[tr], 4, seed + 1)
        best = max(lambdas, key=lambda lam: np.mean([_acc(_fit(X[tr][~f], y[tr][~f], lam), X[tr][f], y[tr][f])
                                                      for f in inner]))
        accs.append(_acc(_fit(X[tr], y[tr], best), X[test], y[test]))
    return float(np.mean(accs)), float(np.std(accs))


def report(out: Path) -> None:
    import pandas as pd

    files = sorted(p for p in out.glob("*.npz") if p.name != "scenes.npz")
    if not files:
        raise SystemExit(f"no model features in {out}; run extract first")
    pd.set_option("display.width", 250, "display.max_columns", 40)
    vis_rows, ground_rows, act_rows = [], [], []
    for f in files:
        z = np.load(f)
        name, hint = f.stem, str(z["hint"])
        keep = z["dx"] >= MIN_DX
        var, col = z["variant"], z["colour"]
        red_left = np.where(z["red_left"], 1.0, -1.0)
        target_left = np.where(col == "red", red_left, -red_left)
        ok = keep & (var == "ok")
        one = ok & (col == "red")                     # one sample per scene for word-independent features
        g = z["scene"]

        r = {"model": name, "hint": hint, "scenes": int(one.sum()),
             "chance": round(max((red_left[one] > 0).mean(), (red_left[one] < 0).mean()), 3)}
        for feat in ("vis_patch", "vis_area", "vis_mean", "wrist_mean"):
            m, s = probe(z[feat][one], red_left[one], g[one])
            r[feat] = f"{m:.3f}±{s:.3f}"
        vis_rows.append(r)

        r = {"model": name, "control vis_patch": f"{probe(z['vis_patch'][ok], target_left[ok], g[ok])[0]:.3f}"}
        for layer in REPORT_LAYERS:
            for tok in ("patch", "word", "lang"):
                r[f"{layer}/{tok}"] = round(probe(z[f'L{layer}_{tok}'][ok], target_left[ok], g[ok])[0], 3)
        ground_rows.append(r)

        windows = {"early": z["actions"][:, :STEPS, :7]}           # arm joints only
        if z["actions"].shape[1] > STEPS:                          # features from before the full chunk was kept
            windows["late"] = z["actions"][:, STEPS:, :7]
        idx = {(sc, c, v): i for i, (sc, c, v) in enumerate(zip(g, col, var))}

        def dist(A, a_key, b_key):
            d = [np.linalg.norm(A[idx[(sc, *a_key)]] - A[idx[(sc, *b_key)]])
                 for sc in np.unique(g[keep]) if (sc, *a_key) in idx and (sc, *b_key) in idx]
            return float(np.mean(d)) if d else float("nan")

        r = {"model": name}
        for wname, W in windows.items():
            A = W.reshape(len(var), -1)
            m, s = probe(A[ok], target_left[ok], g[ok])
            noise = dist(A, ("red", "ok"), ("red", "noise2"))
            r[f"{wname}: action probe"] = f"{m:.3f}±{s:.3f}"
            if hint == "keypoint":
                word = dist(A, ("red", "ok"), ("blue", "kpswap"))   # same keypoint (red slider), word red vs blue
                kp = dist(A, ("red", "ok"), ("red", "kpswap"))      # same word (red), keypoint red vs blue slider
                r[f"{wname}: word/noise"] = round(word / noise, 2)
                r[f"{wname}: keypoint/noise"] = round(kp / noise, 2)
                conflict = keep & (var == "kpswap")
                mod = _fit(A[ok].astype(np.float64), target_left[ok], 1.0)
                pred = np.sign((A[conflict] - mod[0]) / mod[1] @ mod[2] + mod[3])
                r[f"{wname}: conflict follows word"] = round(float((pred == target_left[conflict]).mean()), 3)
            else:
                r[f"{wname}: word/noise"] = round(dist(A, ("red", "ok"), ("blue", "ok")) / noise, 2)
        act_rows.append(r)

    print("== 1. vision: is the RED slider's side decodable from the image tokens Gemma receives? "
          "(probe accuracy, 5-fold by scene; chance = majority rate)")
    print(pd.DataFrame(vis_rows).set_index("model").to_string())
    print("\n== 2. grounding: is the INSTRUCTED slider's side decodable? (columns: layer/token; emb = input "
          "embedding, 0-17 = Gemma 2B layer outputs; patch = slider image token, word = colour word, lang = mean of "
          "instruction tokens). Image features cannot beat 0.5 here (control).")
    print(pd.DataFrame(ground_rows).set_index("model").T.to_string())
    print("\n== 3/4. actions: is the instructed side decodable from the predicted action chunk (early = steps 0-25, "
          "what is executed before replanning; late = steps 25-50), and how much does it move when the word (or the "
          "keypoint) is swapped, relative to a different noise sample? conflict: share of word/keypoint conflicts where "
          "the actions go to the WORD's side (0 = follow the keypoint)")
    print(pd.DataFrame(act_rows).set_index("model").to_string())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("extract")
    a.add_argument("models", nargs="+", help="name=<model dir>:<none|keypoint|crop>")
    a.add_argument("--seeds", type=Path, nargs="+", required=True)
    a.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("report")
    a.add_argument("out", type=Path)
    args = p.parse_args()
    if args.cmd == "extract":
        extract(args.models, args.seeds, args.out)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
