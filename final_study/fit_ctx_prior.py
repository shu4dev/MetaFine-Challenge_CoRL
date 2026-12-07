#!/usr/bin/env python3
"""Fit the three motion-prior arms (none / stage / stage_instr) on one LeRobot demo dataset.

    python final_study/fit_ctx_prior.py \\
        --dataset-root demos/CoRL/toggle_switch_table/mixed/lerobot --name orig

Writes ``<out-dir>/<name>_<context>.npz`` (load with ``ConditionalMotionPrior.load``) and
``<out-dir>/<name>_fit_report.json``. All arms use the same episode split. The report compares
the arms on held-out windows with the raw (Jacobian-corrected) log-likelihood, overall and per
stage: "stage vs none" is what the stage label adds, "stage_instr vs stage" what the colour word
adds. Needs only numpy / torch / pyarrow (no GPU, no simulator, no scikit-learn).

``--head hinge`` fits one-sided roughness thresholds instead (``<name>_hinge_<context>.npz``), usually
on the smooth demos, and with ``--score-dataset`` reports how much another dataset is penalised:

    python final_study/fit_ctx_prior.py --head hinge --dataset-root outputs/demos/smooth/lerobot \\
        --name t3_smooth --score-dataset demos/CoRL/toggle_switch_table/mixed/lerobot

``--head hinge_spec`` is the same hinge on Jaemin's frequency features (``ctx_prior.spectral_features``,
20-action windows) and writes ``<name>_hinge_spec_<context>.npz``; ``match_lambda.py`` then gives it the
pull of an existing hinge arm.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")  # before numpy: the EM oversubscribes threads otherwise

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from final_study.ctx_prior import (CONTEXTS, HINGE_CLASSES, W, demo_windows, fit_conditional,  # noqa: E402
                                   load_demo_episodes)
from final_study.stages import STAGE_NAMES  # noqa: E402


def _penalty_by_stage(prior, win, stage, color, batch: int = 20000) -> dict:
    with torch.no_grad():
        pen = np.concatenate([-prior.log_prob(torch.as_tensor(win[i:i + batch]), stage[i:i + batch],
                                              color[i:i + batch]).numpy() for i in range(0, len(win), batch)])
    out = {"all": {"mean": round(float(pen.mean()), 4), "frac_penalised": round(float((pen > 0).mean()), 4)}}
    for s in np.unique(stage):
        m = stage == s
        out[STAGE_NAMES[s]] = {"mean": round(float(pen[m].mean()), 4), "frac_penalised": round(float((pen[m] > 0).mean()), 4)}
    return out


def fit_hinge_arms(args, root, name, out_dir, data, train, val_eps) -> None:
    """Fit hinge priors on this dataset (the smoothness reference) and score held-out / other demos."""
    head, win_len = args.head, HINGE_CLASSES[args.head].win_len
    other = None
    if args.score_dataset:
        other = demo_windows(load_demo_episodes(args.score_dataset), stride=args.stride, win_len=win_len)
    report = {"dataset_root": str(root), "name": name, "head": head, "win_len": win_len, "coverage": args.coverage,
              "val_episodes": sorted(int(e) for e in val_eps), "score_dataset": args.score_dataset, "contexts": {}}
    for context in args.contexts or ["none", "stage"]:
        prior, info = fit_conditional(data, train, context, min_windows=args.min_windows, head=head,
                                      coverage=args.coverage)
        path = out_dir / f"{name}_{head}_{context}.npz"
        prior.save(path, meta={"dataset_root": str(root), "head": head, "coverage": args.coverage})
        entry = {"file": str(path), "heads": info,
                 "held_out_penalty": _penalty_by_stage(prior, data["win"][~train], data["stage"][~train],
                                                       data["color"][~train])}
        if other is not None:
            entry["score_dataset_penalty"] = _penalty_by_stage(prior, other["win"], other["stage"], other["color"])
        report["contexts"][context] = entry
        msg = f"[{head} {context:5s}] held-out reference windows: {entry['held_out_penalty']['all']}"
        if other is not None:
            msg += f" | score dataset: {entry['score_dataset_penalty']}"
        print(msg)
    rep_path = out_dir / f"{name}_{head}_fit_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {rep_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", required=True, help="the .../lerobot folder used for training")
    p.add_argument("--name", default=None, help="file prefix (default: the dataset folder's parent name)")
    p.add_argument("--out-dir", default=str(_REPO / "final_study" / "priors"))
    p.add_argument("--val-frac", type=float, default=0.15, help="share of episodes held out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--min-windows", type=int, default=500)
    p.add_argument("--head", choices=["gmm", "hinge", "hinge_spec"], default="gmm",
                   help="gmm: the abstract's likelihood prior; hinge: one-sided roughness thresholds; "
                        "hinge_spec: the hinge on Jaemin's frequency features")
    p.add_argument("--coverage", type=float, default=0.9,
                   help="hinge: share of reference windows left unpenalised")
    p.add_argument("--contexts", nargs="+", default=None, choices=list(CONTEXTS),
                   help="default: all three for gmm, none + stage for hinge")
    p.add_argument("--score-dataset", default=None,
                   help="hinge: also report the penalty of every window of this dataset (e.g. the original demos)")
    args = p.parse_args()

    root = Path(args.dataset_root)
    name = args.name or root.resolve().parent.name
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    episodes = load_demo_episodes(root)
    win_len = HINGE_CLASSES[args.head].win_len if args.head in HINGE_CLASSES else W
    data = demo_windows(episodes, stride=args.stride, win_len=win_len)
    rng = np.random.default_rng(args.seed)
    ep_ids = np.unique(data["episode"])
    val_eps = rng.choice(ep_ids, size=max(1, round(args.val_frac * len(ep_ids))), replace=False)
    train = ~np.isin(data["episode"], val_eps)
    print(f"{len(episodes)} episodes, {len(data['win'])} windows of {win_len}; {len(val_eps)} episodes held out")
    print("windows per stage:", {STAGE_NAMES[s]: int((data["stage"] == s).sum()) for s in np.unique(data["stage"])})
    if args.head in HINGE_CLASSES:
        fit_hinge_arms(args, root, name, out_dir, data, train, val_eps)
        return

    win_va = torch.as_tensor(data["win"][~train])
    st_va, co_va = data["stage"][~train], data["color"][~train]
    noise = np.random.default_rng(1).normal(size=win_va.shape) * 0.25 * data["win"][train].reshape(-1, 7).std(0)
    report = {"dataset_root": str(root), "name": name, "n_episodes": len(episodes),
              "val_episodes": sorted(int(e) for e in val_eps), "contexts": {}}
    for context in CONTEXTS:
        prior, info = fit_conditional(data, train, context, min_windows=args.min_windows, ks=tuple(args.ks))
        path = out_dir / f"{name}_{context}.npz"
        prior.save(path, meta={"dataset_root": str(root), "val_episodes": report["val_episodes"]})
        with torch.no_grad():
            lp = prior.log_prob(win_va, st_va, co_va, raw=True).numpy()
            lp_noisy = prior.log_prob(win_va + torch.as_tensor(noise), st_va, co_va, raw=True).numpy()
        entry = {"file": str(path), "heads": info, "val_ll_raw": round(float(lp.mean()), 4),
                 "val_ll_raw_by_stage": {STAGE_NAMES[s]: round(float(lp[st_va == s].mean()), 4)
                                         for s in np.unique(st_va)},
                 "noise_lowers_ll_frac": round(float((lp_noisy < lp).mean()), 4)}
        report["contexts"][context] = entry
        print(f"[{context:11s}] heads {list(prior.priors)}  held-out raw ll {entry['val_ll_raw']:.3f}  "
              f"by stage {entry['val_ll_raw_by_stage']}  noise lowers ll for {entry['noise_lowers_ll_frac']:.0%}")

    c = report["contexts"]
    report["gain"] = {
        "stage_vs_none": round(c["stage"]["val_ll_raw"] - c["none"]["val_ll_raw"], 4),
        "stage_instr_vs_stage": round(c["stage_instr"]["val_ll_raw"] - c["stage"]["val_ll_raw"], 4),
        "note": "mean held-out log-likelihood per window (nats); > 0 means the extra context helps",
    }
    print(f"gain from stage label: {report['gain']['stage_vs_none']:+.3f} nats/window; "
          f"from colour word on top: {report['gain']['stage_instr_vs_stage']:+.3f} nats/window")
    rep_path = out_dir / f"{name}_fit_report.json"
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {rep_path}")


if __name__ == "__main__":
    main()
