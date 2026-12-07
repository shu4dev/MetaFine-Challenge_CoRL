"""Sanity checks for the LDA / grouped-CV machinery in ``Code_Jaemin.direction_study``."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Code_Jaemin.direction_study import N_FOLDS, fit_lda, grouped_cv_accuracy  # noqa: E402


def _episodes(n_eps=40, per_ep=6, shift=0.0, seed=0):
    """Two classes; ``shift`` separates their feature means. Chunks within an episode share a label."""
    rng = np.random.default_rng(seed)
    ep_label = np.arange(n_eps) % 2
    ep_ids = np.repeat(np.arange(n_eps), per_ep)
    x = rng.normal(size=(len(ep_ids), 3))
    x[:, 0] += shift * ep_label[ep_ids]
    folds = np.arange(n_eps) % N_FOLDS
    return x, ep_label, ep_ids, folds


def test_lda_separates_shifted_classes():
    x, ep_label, ep_ids, folds = _episodes(shift=4.0)
    acc = grouped_cv_accuracy(x, ep_label[ep_ids], ep_ids, folds, 2)
    assert acc > 0.95


def test_lda_is_near_chance_without_signal():
    accs = []
    for seed in range(5):
        x, ep_label, ep_ids, folds = _episodes(shift=0.0, seed=seed)
        accs.append(grouped_cv_accuracy(x, ep_label[ep_ids], ep_ids, folds, 2))
    assert 0.35 < np.mean(accs) < 0.65


def test_fit_lda_handles_three_classes():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1, 2], 50)
    x = rng.normal(size=(150, 2)) + 5 * np.eye(3)[y][:, :2]
    pred = fit_lda(x, y, 3)(x)
    assert (pred == y).mean() > 0.9
