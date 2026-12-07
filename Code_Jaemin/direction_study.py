"""Can the instruction be recovered from a single action chunk? (follow-up to prelim_study)

For each feature set and each progress bucket, a shrinkage LDA is trained to predict the
instruction from one chunk. Accuracy comes from episode-grouped K-fold cross-validation, so
chunks of one episode never sit in both train and test. The null distribution shuffles the
instruction labels across *episodes* and repeats the whole procedure.

Feature sets:
    magnitude    6-d, sign-agnostic ``motion_features`` (what prelim_study used)
    directional  7-d signed net displacement per joint
    both         13-d concatenation

Usage:
    python -m Code_Jaemin.direction_study --task toggle_switch_table
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from Code_Jaemin.demo_data import extract_chunks, load_episodes
from Code_Jaemin.motion_features import FeatureSpec, directional_features, motion_features

REPO_ROOT = Path(__file__).resolve().parents[1]
N_FOLDS = 5
N_PERM = 200
SHRINKAGE = 0.1


def fit_lda(x: np.ndarray, y: np.ndarray, n_classes: int):
    """Shrinkage LDA on standardised features. Returns a predict function."""
    mu, sd = x.mean(0), x.std(0) + 1e-8
    z = (x - mu) / sd
    means = np.stack([z[y == k].mean(0) if (y == k).any() else np.zeros(z.shape[1]) for k in range(n_classes)])
    resid = z - means[y]
    cov = resid.T @ resid / max(len(z) - n_classes, 1)
    cov = (1 - SHRINKAGE) * cov + SHRINKAGE * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    prec = np.linalg.inv(cov)
    priors = np.log(np.maximum(np.bincount(y, minlength=n_classes) / len(y), 1e-12))

    def predict(xq: np.ndarray) -> np.ndarray:
        zq = (xq - mu) / sd
        scores = zq @ prec @ means.T - 0.5 * np.einsum("kd,de,ke->k", means, prec, means) + priors
        return scores.argmax(1)

    return predict


def grouped_cv_accuracy(x, y_chunk, ep_ids, folds, n_classes) -> float:
    """``folds``: (n_episodes,) fold id per episode. Mean accuracy over chunks."""
    chunk_fold = folds[ep_ids]
    correct = 0
    for f in range(N_FOLDS):
        tr, te = chunk_fold != f, chunk_fold == f
        if not te.any() or len(np.unique(y_chunk[tr])) < n_classes:
            continue
        correct += (fit_lda(x[tr], y_chunk[tr], n_classes)(x[te]) == y_chunk[te]).sum()
    return correct / len(x)


def evaluate(x, ep_ids, ep_label, folds, n_classes, rng) -> dict:
    acc = grouped_cv_accuracy(x, ep_label[ep_ids], ep_ids, folds, n_classes)
    null = np.array(
        [grouped_cv_accuracy(x, rng.permutation(ep_label)[ep_ids], ep_ids, folds, n_classes) for _ in range(N_PERM)]
    )
    return {
        "accuracy": round(float(acc), 4),
        "null_mean": round(float(null.mean()), 4),
        "null_95th": round(float(np.quantile(null, 0.95)), 4),
        "p": round(float((1 + (null >= acc).sum()) / (1 + N_PERM)), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--buckets", type=int, default=3)
    args = ap.parse_args()

    episodes = load_episodes(REPO_ROOT / "demos" / "CoRL" / args.task / "mixed" / "lerobot")
    instructions = sorted({e.instruction for e in episodes})
    ep_label = np.array([instructions.index(e.instruction) for e in episodes])
    n_classes = len(instructions)

    chunks, ep_ids, progress = [], [], []
    for i, e in enumerate(episodes):
        c, p = extract_chunks(e, args.horizon, args.stride)
        chunks.append(c)
        ep_ids += [i] * len(c)
        progress.append(p)
    chunks, progress, ep_ids = np.concatenate(chunks), np.concatenate(progress), np.array(ep_ids)
    t = torch.from_numpy(chunks)
    feature_sets = {
        "magnitude": motion_features(t, FeatureSpec()).numpy(),
        "directional": directional_features(t).numpy(),
    }
    feature_sets["both"] = np.concatenate([feature_sets["magnitude"], feature_sets["directional"]], axis=1)
    bucket = np.minimum((progress * args.buckets).astype(int), args.buckets - 1)

    rng = np.random.default_rng(0)
    # Episodes are assigned to folds once, balanced over instructions.
    folds = np.empty(len(episodes), int)
    for k in range(n_classes):
        idx = rng.permutation(np.where(ep_label == k)[0])
        folds[idx] = np.arange(len(idx)) % N_FOLDS

    results = {}
    for scope, mask in [("all", np.ones(len(chunks), bool))] + [(f"bucket{b}", bucket == b) for b in range(args.buckets)]:
        results[scope] = {"chunks": int(mask.sum())}
        for name, x in feature_sets.items():
            results[scope][name] = evaluate(x[mask], ep_ids[mask], ep_label, folds, n_classes, rng)

    out = {"task": args.task, "instructions": instructions, "chance": round(1 / n_classes, 4), "n_perm": N_PERM, "results": results}
    out_path = REPO_ROOT / "Code_Jaemin" / "results" / f"direction_{args.task}.json"
    out_path.write_text(json.dumps(out, indent=2))

    print(f"{args.task}: classes={instructions}, chance={out['chance']}")
    print(f"{'scope':<10}{'chunks':>7}  " + "  ".join(f"{n:^28}" for n in feature_sets))
    for scope, r in results.items():
        cells = [f"acc {r[n]['accuracy']:.3f} (null95 {r[n]['null_95th']:.3f}, p={r[n]['p']:.3f})" for n in feature_sets]
        print(f"{scope:<10}{r['chunks']:>7}  " + "  ".join(f"{c:<28}" for c in cells))
    print(f"saved {out_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
