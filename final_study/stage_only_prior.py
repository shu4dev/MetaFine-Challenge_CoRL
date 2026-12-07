#!/usr/bin/env python3
"""Keep some stage heads of a stage-conditioned hinge prior and switch the others off.

    python final_study/stage_only_prior.py final_study/priors/t3_smooth_hinge_stage.npz \\
        final_study/priors/t3_c38ha_hinge_stage.npz --keep s0

Kept heads are copied unchanged (thresholds and scales). Every other head, the "all" fallback included,
gets thresholds of OFF_THR, far above any roughness feature, so its penalty is exactly 0 and so is its
gradient. Used for C38H-A (final_study/README.md, "T3 combined"): the smooth-demo hinge in the approach
stage only, off in the press stage (Dongheon's look pause) and the idle tail.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from final_study.ctx_prior import HINGE_CLASSES, ConditionalMotionPrior  # noqa: E402

OFF_THR = 1e6  # roughness features are log ratios of order 1


def stage_only(src: ConditionalMotionPrior, keep: set[str]) -> ConditionalMotionPrior:
    if src.context != "stage":
        raise ValueError(f"needs a stage-conditioned prior, got context {src.context!r}")
    missing = keep - set(src.priors)
    if missing:
        raise ValueError(f"no heads {sorted(missing)} in the prior (have {sorted(src.priors)})")
    heads = {}
    for key, head in src.priors.items():
        if getattr(head, "kind", "gmm") not in HINGE_CLASSES:
            raise ValueError(f"head {key!r} is not a hinge")
        thr = head.thr if key in keep else torch.full_like(head.thr, OFF_THR)
        heads[key] = type(head)(thr.numpy(), head.scale.numpy())
    return ConditionalMotionPrior(src.context, heads)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--keep", nargs="+", required=True, help="stage heads to keep, e.g. s0")
    a = p.parse_args()
    src = ConditionalMotionPrior.load(a.src)
    out = stage_only(src, set(a.keep))
    meta = {k: v for k, v in getattr(src, "meta", {}).items() if k not in ("context", "keys", "W", "kinds")}
    out.save(a.out, meta={**meta, "derived_from": str(a.src), "kept_heads": sorted(a.keep), "off_thr": OFF_THR})
    print(f"[stage_only_prior] {a.out}: kept {sorted(a.keep)} of {sorted(src.priors)}, others off (thr {OFF_THR:g})")


if __name__ == "__main__":
    main()
