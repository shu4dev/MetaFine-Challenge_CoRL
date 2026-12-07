"""Differentiable motion features of an action chunk (module A of the motion-prior plan).

Input is a chunk of joint-delta actions ``a`` of shape ``(B, H, D)`` (the gripper
dimension must already be stripped). The feature vector per chunk is

    [ log rms(diff1), log rms(diff2), log E_band_0, ..., log E_band_{K-1} ]

* ``diff1`` / ``diff2``: first and second temporal differences, a proxy for how fast
  the action changes and for jerk. RMS is taken over time and joints.
* ``E_band_k``: spectral energy (summed over joints) of the mean-removed, Hann-windowed
  chunk inside frequency band ``k``. Frequencies are in Hz and need ``fps``.

Logs keep the features on a comparable scale and make a Gaussian / GMM prior sensible.
Everything is plain torch so gradients flow back to the predicted actions.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

EPS = 1e-8

# Edges in Hz. Control runs at 20 Hz (dt = 0.05 s, docs/SETUP.md "What the demos look like"; the
# LeRobot metadata "fps: 30" is only a label). With H = 50 the FFT resolution is 0.4 Hz and
# Nyquist is 10 Hz, matching decision D2 (band energies below 10 Hz).
DEFAULT_BAND_EDGES_HZ: tuple[float, ...] = (0.0, 1.5, 3.0, 5.0, 10.0)


@dataclass(frozen=True)
class FeatureSpec:
    fps: float = 20.0  # physical control rate, not the dataset's nominal 30
    band_edges_hz: tuple[float, ...] = DEFAULT_BAND_EDGES_HZ

    @property
    def num_bands(self) -> int:
        return len(self.band_edges_hz) - 1

    @property
    def dim(self) -> int:
        return 2 + self.num_bands

    def names(self) -> list[str]:
        bands = [f"E[{lo:g},{hi:g})Hz" for lo, hi in zip(self.band_edges_hz[:-1], self.band_edges_hz[1:])]
        return ["rms_diff1", "rms_diff2", *bands]


def _band_masks(h: int, spec: FeatureSpec, device: torch.device) -> torch.Tensor:
    """(K, H//2+1) float masks over rfft bins. The last band includes the Nyquist bin."""
    freqs = torch.fft.rfftfreq(h, d=1.0 / spec.fps).to(device)
    edges = spec.band_edges_hz
    masks = []
    for k, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        last = k == len(edges) - 2
        m = (freqs >= lo) & ((freqs <= hi) if last else (freqs < hi))
        masks.append(m)
    return torch.stack(masks).to(torch.float32)


def motion_features(a: torch.Tensor, spec: FeatureSpec | None = None) -> torch.Tensor:
    """Return features of shape ``(B, spec.dim)`` for chunks ``a`` of shape ``(B, H, D)``."""
    spec = spec or FeatureSpec()
    if a.ndim != 3:
        raise ValueError(f"expected (B, H, D), got {tuple(a.shape)}")
    b, h, _ = a.shape
    if h < 4:
        raise ValueError(f"need at least 4 steps for a second difference and a spectrum, got H={h}")

    d1 = a[:, 1:] - a[:, :-1]
    d2 = d1[:, 1:] - d1[:, :-1]
    rms1 = d1.pow(2).mean(dim=(1, 2)).add(EPS).sqrt()
    rms2 = d2.pow(2).mean(dim=(1, 2)).add(EPS).sqrt()

    x = a - a.mean(dim=1, keepdim=True)
    window = torch.hann_window(h, periodic=False, device=a.device, dtype=a.dtype)
    spec_pow = torch.fft.rfft(x * window[None, :, None], dim=1).abs().pow(2)  # (B, F, D)
    spec_pow = spec_pow.sum(dim=2) / h  # (B, F), joints summed
    masks = _band_masks(h, spec, a.device).to(a.dtype)  # (K, F)
    band = spec_pow @ masks.T  # (B, K)

    return torch.cat([rms1.log()[:, None], rms2.log()[:, None], band.add(EPS).log()], dim=1)


def directional_features(a: torch.Tensor) -> torch.Tensor:
    """Signed net displacement per joint, ``(B, D)``: the sum of the deltas over the chunk.

    ``motion_features`` only sees magnitude and frequency content. Instructions that differ in
    *where* the arm goes (left / right, red / blue) change the sign and size of this vector.
    """
    if a.ndim != 3:
        raise ValueError(f"expected (B, H, D), got {tuple(a.shape)}")
    return a.sum(dim=1)
