"""T3 observation hints, shared by training (dagger/train.py), rollouts (dagger/rollout.py) and
evaluation (tools/run_eval.py --t3-hint).

Both hints come from the scene's FIRST base-camera frame (camera and switch don't move; later the
arm covers the switch). tools/target_mask.find_target locates the two sliders by colour.

  keypoint  4 numbers appended to the (already normalised) state, so they reach the action expert:
            the instructed slider's pixel position scaled to [-1, 1], and the instructed-minus-other
            offset in px / 10 (~0.4-1.1 at 512 px, the scale of tools/target_mask.target_offset).
  crop      a CROP x CROP px window of the CURRENT base frame, centred between the two sliders and
            resized to 224 x 224, in pi0's unused third image slot. Unlike the target view in
            tools/target_mask.py it is live (shows the gripper reaching the sliders) and has no dot,
            so it adds resolution only, not the answer.

A scene record (one per training episode, see scene_info) is
    {"colour": "red", "target": [x, y], "other": [x, y], "size": [W, H]}   (pixels of the base frame)
or None when a slider was not found; then the keypoint is zeros and the crop is the image centre.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tools.target_mask import BASE, SLOT, STATE, colour_of, find_target, to_uint8

MODES = ("none", "keypoint", "crop")
CROP = 96          # px of the 512 px base frame; 224 / 96 = 2.3x zoom, ~5x what pi0 sees by default
KEYPOINT_DIM = 4
OUT = 224


def scene_info(rgb: np.ndarray, colour: str) -> dict | None:
    """Scene record from a uint8 HxWx3 base frame and the instructed colour, or None."""
    other = "blue" if colour == "red" else "red"
    a, b = find_target(rgb, colour), find_target(rgb, other)
    if a is None or b is None:
        return None
    return {"colour": colour, "target": [float(a[0][0]), float(a[0][1])],
            "other": [float(b[0][0]), float(b[0][1])], "size": [int(rgb.shape[1]), int(rgb.shape[0])]}


def keypoint(info: dict | None) -> np.ndarray:
    if info is None:
        return np.zeros(KEYPOINT_DIM, np.float32)
    (tx, ty), (ox, oy), (w, h) = info["target"], info["other"], info["size"]
    return np.array([2 * tx / w - 1, 2 * ty / h - 1, (tx - ox) / 10, (ty - oy) / 10], np.float32)


def crop_centre(info: dict | None) -> np.ndarray:
    """Midpoint of the two sliders as a fraction of the frame (x, y); the frame centre if unknown."""
    if info is None:
        return np.array([0.5, 0.5], np.float32)
    (tx, ty), (ox, oy), (w, h) = info["target"], info["other"], info["size"]
    return np.array([(tx + ox) / 2 / w, (ty + oy) / 2 / h], np.float32)


def crop_view(images: torch.Tensor, centres: torch.Tensor, crop: int = CROP) -> torch.Tensor:
    """(B, 3, H, W) images in [0, 1] and (B, 2) fractional centres -> (B, 3, 224, 224) zoomed crops.

    ``crop`` is in pixels of a 512 px frame and scales with the actual frame size.
    """
    _, _, H, W = images.shape
    c = max(8, round(crop * W / 512))
    out = []
    for img, (fx, fy) in zip(images, centres.tolist()):
        x0 = int(np.clip(round(fx * W - c / 2), 0, W - c))
        y0 = int(np.clip(round(fy * H - c / 2), 0, H - c))
        out.append(img[:, y0:y0 + c, x0:x0 + c])
    crops = torch.stack(out).float()
    return F.interpolate(crops, size=(OUT, OUT), mode="bilinear", align_corners=False).clamp(0, 1)


def apply_hint(batch: dict, mode: str, kp: torch.Tensor | None = None, centres: torch.Tensor | None = None,
               crop: int = CROP) -> dict:
    """Add the hint to a preprocessed pi0 batch (renamed keys, normalised state)."""
    if mode == "keypoint":
        s = batch[STATE]
        return {**batch, STATE: torch.cat([s, kp.to(s.device, s.dtype)], -1)}
    if mode == "crop":
        return {**batch, SLOT: crop_view(batch[BASE], centres, crop).to(batch[BASE].device)}
    return batch


def save_table(path: Path, infos: list[dict | None]) -> None:
    Path(path).write_text(json.dumps(infos) + "\n")


def load_table(path: Path) -> tuple[torch.Tensor, torch.Tensor, list[dict | None]]:
    """Per-episode keypoints (N, 4) and crop centres (N, 2) from a scene table."""
    infos = json.loads(Path(path).read_text())
    kp = torch.from_numpy(np.stack([keypoint(i) for i in infos]))
    centres = torch.from_numpy(np.stack([crop_centre(i) for i in infos]))
    return kp, centres, infos


def enable_hint(policy, mode: str, crop: int = CROP) -> None:
    """Eval / rollouts: build the scene record from the first chunk of each episode, reuse it until reset()."""
    if mode == "none":
        return
    if mode not in MODES:
        raise ValueError(f"unknown hint mode {mode!r}")
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS

    predict, reset = policy.predict_action_chunk, policy.reset
    state: dict = {"kp": None, "centres": None, "infos": None}

    def reset_(*a, **kw):
        state.update(kp=None, centres=None, infos=None)
        return reset(*a, **kw)

    def predict_(batch, **kw):
        if state["infos"] is None:
            infos = [scene_info(to_uint8(img), colour_of(tok))
                     for img, tok in zip(batch[BASE], batch[OBS_LANGUAGE_TOKENS])]
            if any(i is None for i in infos):
                print("[t3_hint] WARNING: slider not found; hint is empty", flush=True)
            state.update(infos=infos, kp=torch.from_numpy(np.stack([keypoint(i) for i in infos])),
                         centres=torch.from_numpy(np.stack([crop_centre(i) for i in infos])))
        return predict(apply_hint(batch, mode, state["kp"], state["centres"], crop), **kw)

    policy.reset, policy.predict_action_chunk = reset_, predict_
    policy.t3_hint_state = state   # rollouts read the scene record from here
