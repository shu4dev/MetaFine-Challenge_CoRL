"""CPU tests for ``Code_Jaemin.motion_features`` and ``Code_Jaemin.demo_data``.

Run with ``pytest Code_Jaemin/tests``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from Code_Jaemin.demo_data import Episode, extract_chunks  # noqa: E402
from Code_Jaemin.motion_features import FeatureSpec, directional_features, motion_features  # noqa: E402

SPEC = FeatureSpec(fps=20.0)
H = 50
T = torch.arange(H, dtype=torch.float32) / SPEC.fps


def _chunk(signal: torch.Tensor, joints: int = 7) -> torch.Tensor:
    """(1, H, joints) with the same 1-D signal on every joint."""
    return signal[None, :, None].repeat(1, 1, joints)


def test_output_shape_and_names():
    a = torch.randn(5, H, 7)
    f = motion_features(a, SPEC)
    assert f.shape == (5, SPEC.dim)
    assert len(SPEC.names()) == SPEC.dim
    assert torch.isfinite(f).all()


def test_constant_chunk_has_floor_features():
    f = motion_features(_chunk(torch.full((H,), 0.3)), SPEC)
    # Differences and spectrum are all zero, so every feature sits at log(EPS)-ish floor.
    assert (f < math.log(1e-3)).all()


def test_linear_ramp_has_constant_first_diff_and_no_jerk():
    slope = 0.02
    f = motion_features(_chunk(slope * torch.arange(H, dtype=torch.float32)), SPEC)
    assert f[0, 0].exp().item() == pytest.approx(slope, rel=1e-3)
    assert f[0, 1].exp().item() < 1e-3  # second difference is ~0


@pytest.mark.parametrize("freq_hz, band", [(0.9, 0), (2.4, 1), (4.0, 2), (8.0, 3)])
def test_sinusoid_energy_lands_in_its_band(freq_hz, band):
    f = motion_features(_chunk(torch.sin(2 * math.pi * freq_hz * T)), SPEC)
    energies = f[0, 2:]
    assert int(energies.argmax()) == band


def test_higher_frequency_means_more_jerk():
    slow = motion_features(_chunk(torch.sin(2 * math.pi * 1.0 * T)), SPEC)
    fast = motion_features(_chunk(torch.sin(2 * math.pi * 6.0 * T)), SPEC)
    assert fast[0, 1] > slow[0, 1]


def test_amplitude_scaling_shifts_log_features_by_log_scale():
    a = torch.randn(1, H, 7)
    f1, f2 = motion_features(a, SPEC), motion_features(3.0 * a, SPEC)
    # rms features scale by 3, band energies by 3^2.
    assert (f2[0, :2] - f1[0, :2]).tolist() == pytest.approx([math.log(3)] * 2, abs=1e-3)
    assert (f2[0, 2:] - f1[0, 2:]).tolist() == pytest.approx([2 * math.log(3)] * SPEC.num_bands, abs=1e-3)


def test_gradients_flow_and_are_finite():
    a = torch.randn(4, H, 7, requires_grad=True)
    motion_features(a, SPEC).sum().backward()
    assert a.grad is not None and torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0


def test_directional_features_are_signed_and_sum_over_time():
    a = torch.zeros(2, H, 7)
    a[0, :, 2] = 0.01
    a[1, :, 2] = -0.01
    d = directional_features(a)
    assert d.shape == (2, 7)
    assert d[0, 2].item() == pytest.approx(0.5) and d[1, 2].item() == pytest.approx(-0.5)
    # Magnitude features cannot tell the two chunks apart; directional ones can.
    f = motion_features(a, SPEC)
    assert torch.allclose(f[0], f[1], atol=1e-5)


def test_directional_features_bad_input_raises():
    with pytest.raises(ValueError):
        directional_features(torch.randn(H, 7))


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        motion_features(torch.randn(H, 7), SPEC)
    with pytest.raises(ValueError):
        motion_features(torch.randn(2, 3, 7), SPEC)


def test_extract_chunks_windows_and_progress():
    ep = Episode(index=0, instruction="x", actions=np.arange(120 * 8, dtype=np.float32).reshape(120, 8), timestamps=np.zeros(120, np.float32))
    chunks, progress = extract_chunks(ep, horizon=50, stride=10)
    assert chunks.shape == (8, 50, 7)  # starts 0..70
    np.testing.assert_array_equal(chunks[1], ep.actions[10:60, :7])  # gripper dim stripped
    assert progress[0] == pytest.approx(25 / 120) and progress[-1] == pytest.approx(95 / 120)


def test_extract_chunks_short_episode_is_empty():
    ep = Episode(index=0, instruction="x", actions=np.zeros((30, 8), np.float32), timestamps=np.zeros(30, np.float32))
    chunks, progress = extract_chunks(ep, horizon=50)
    assert chunks.shape[0] == 0 and progress.shape[0] == 0
