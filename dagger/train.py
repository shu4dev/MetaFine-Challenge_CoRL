#!/usr/bin/env python3
"""lerobot-train with an optional T3 observation hint (dagger/hints.py). Same arguments as lerobot-train.

    T3_HINT=keypoint T3_SCENES=<dataset root>/t3_scenes.json python dagger/train.py [lerobot-train args]

  T3_HINT    none (plain lerobot-train, the default) | keypoint | crop
  T3_SCENES  one scene record per dataset episode (dagger/build_dataset.py); required unless none
  T3_CROP    crop size in px of the 512 px frame for crop (default dagger.hints.CROP)
  T3_CONTRAST  margin of the teammate's colour-word contrastive loss (gmm_test/contrast/train_contrast.py):
             a second pass with red <-> blue swapped in the instruction must have a flow-matching loss at least
             this much higher, so the actions have to depend on the word (CONTRAST_LAMBDA, default 1, weights it)
  CONTRAST_DIVERGE  with T3_CONTRAST: t3_diverge.json (look/contrast_mask.py); the masked loss (dagger/contrast.py)
             compares the words only on target steps whose demonstrated motion depends on the instruction
  CONTRAST_DIMS  with T3_CONTRAST: compare only the first N action dims (7 = arm joints, not the gripper)
  T3_PREF    pairs.json of look/pref.py: add the counterfactual preference loss (look/pref_loss.py; PREF_K, PREF_BETA,
             PREF_LOG). Not combinable with T3_CONTRAST.

The hint is added in the training forward by episode_index, exactly as tools/run_eval.py --t3-hint
adds it at evaluation (gmm_test/color_mask/train_mask.py does the same for the target view).
Evaluate with the same hint: tools/run_eval.py ... --t3-hint <mode> [--t3-crop N].
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dagger.hints import CROP, MODES, apply_hint, load_table  # noqa: E402

CONTRAST = os.environ.get("T3_CONTRAST")
if CONTRAST:
    os.environ["CONTRAST_MARGIN"] = CONTRAST
    if os.environ.get("CONTRAST_DIVERGE") or os.environ.get("CONTRAST_DIMS"):
        import dagger.contrast  # noqa: E402,F401  the masked version; patches PI0Policy.forward (training only)
    else:
        import gmm_test.contrast.train_contrast  # noqa: E402,F401  patches PI0Policy.forward (training passes only)

if os.environ.get("T3_PREF"):
    if CONTRAST:
        raise SystemExit("T3_PREF and T3_CONTRAST both patch PI0Policy.forward: use one")
    import look.pref_loss  # noqa: E402,F401  patches PI0Policy.forward (training passes only)

MODE = os.environ.get("T3_HINT", "none")
CROP_PX = int(os.environ.get("T3_CROP", CROP))
if MODE not in MODES:
    raise SystemExit(f"T3_HINT must be one of {MODES}, got {MODE!r}")

if MODE != "none":
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies.pi0 import modeling_pi0 as M

    root = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--dataset.root="))
    KP, CENTRES, infos = load_table(os.environ["T3_SCENES"])
    n_eps = LeRobotDatasetMetadata(Path(root).name, root=root).total_episodes
    if len(infos) != n_eps:
        raise SystemExit(f"T3_SCENES has {len(infos)} records but {root} has {n_eps} episodes")
    print(f"[t3_hint] {MODE} (crop {CROP_PX}) for {n_eps} episodes, {sum(i is None for i in infos)} without "
          f"a scene record", flush=True)
    _forward = M.PI0Policy.forward

    def forward(self, batch, reduction="mean"):
        ep = batch["episode_index"].long().cpu()
        return _forward(self, apply_hint(batch, MODE, KP[ep], CENTRES[ep], CROP_PX), reduction)

    M.PI0Policy.forward = forward

if __name__ == "__main__":
    from lerobot.scripts.lerobot_train import main

    main()
    out = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), None)
    if out:  # provenance: which hint the checkpoints expect at evaluation
        Path(out, "t3_hint.json").write_text(json.dumps(
            {"hint": MODE, "crop": CROP_PX, "scenes": os.environ.get("T3_SCENES"),
             "contrast_margin": float(CONTRAST) if CONTRAST else None,
             "contrast_lambda": float(os.environ.get("CONTRAST_LAMBDA", "1")) if CONTRAST else None,
             "contrast_diverge": os.environ.get("CONTRAST_DIVERGE") if CONTRAST else None,
             "contrast_dims": os.environ.get("CONTRAST_DIMS") if CONTRAST else None,
             "pref_pairs": os.environ.get("T3_PREF"), "pref_k": os.environ.get("PREF_K", "2") if os.environ.get("T3_PREF") else None,
             "pref_beta": os.environ.get("PREF_BETA", "40") if os.environ.get("T3_PREF") else None}) + "\n")
