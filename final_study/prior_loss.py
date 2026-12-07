"""The prior term of the training loss, as plain functions (no lerobot import, unit-testable).

pi0 (lerobot 0.4.4) trains on ``x_t = t * noise + (1 - t) * A`` and predicts ``v ~ noise - A``,
so the one-step clean estimate is ``A_hat = x_t - t * v`` (equal to ``A`` when ``v`` is exact).
The prior scores every L-action window of ``A_hat`` (7 arm joints, un-normalised delta actions;
L = ``prior.win_len``: W = 10, or 20 for the hinge_spec head):

    aux = sum_{b,w} (1 - t_b) * valid_{b,w} * (-log p(window_{b,w} | stage_{b,w}, colour_b))
          / sum_{b,w} (1 - t_b) * valid_{b,w}

This is the midterm loss (gmm_test/train_prior.py) with a context per window.
"""

from __future__ import annotations

import torch

from gmm_test.prior import W

ARM = 7
RED_TOKEN, BLUE_TOKEN = 3118, 3868  # PaliGemma ids of " red" / " blue" (as in gmm_test/contrast)
GREEN_TOKEN = 4433                  # " green" (T4; checked with google/paligemma-3b-pt-224's tokenizer)
COLOUR_TOKENS = (RED_TOKEN, BLUE_TOKEN, GREEN_TOKEN)  # same order as ctx_prior.COLOR_WORDS


def colour_from_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """``(B, L)`` instruction token ids -> ``(B,)`` colour id (0 red, 1 blue, 2 green; -1 none or several)."""
    hits = torch.stack([(tokens == t).any(1) for t in COLOUR_TOKENS], dim=1)  # (B, 3)
    out = torch.full((tokens.shape[0],), -1, dtype=torch.long, device=tokens.device)
    one = hits.sum(1) == 1
    out[one] = hits[one].float().argmax(1)
    return out


def denoised_chunk(noise: torch.Tensor, time: torch.Tensor, v: torch.Tensor, actions: torch.Tensor,
                   mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    """Normalised, padded ``(B, H, D)`` tensors -> raw arm actions ``(B, H, 7)`` of ``A_hat``."""
    t = time[:, None, None]
    x_t = t * noise + (1 - t) * actions
    a_hat = (x_t - t * v)[:, :, :ARM]
    return a_hat * std.to(a_hat) + mean.to(a_hat)


def window_valid(action_is_pad: torch.Tensor | None, batch: int, n_windows: int, device,
                 win_len: int = W) -> torch.Tensor:
    """``(B, N)`` True for windows that touch no padded action."""
    if action_is_pad is None:
        return torch.ones(batch, n_windows, dtype=torch.bool, device=device)
    return ~action_is_pad.to(device).unfold(1, win_len, 1).any(-1)


def prior_aux(prior, a_hat: torch.Tensor, time: torch.Tensor, stage: torch.Tensor, colour: torch.Tensor,
              valid: torch.Tensor, t_max: float = 1.0) -> tuple[torch.Tensor, dict]:
    """Weighted mean window NLL (scalar, differentiable in ``a_hat``) and per-stage logging values.

    ``a_hat`` (B, H, 7) raw; ``time`` (B,); ``stage`` (B, N); ``colour`` (B,);
    ``valid`` (B, N) bool. N = H - L + 1 with L = ``prior.win_len`` (W when the prior has none).

    ``t_max`` < 1 keeps only samples with noise level ``time < t_max``. At high noise the one-step
    estimate is close to the mean of many demos, so it is smooth already and the prior is met without
    changing what the sampler outputs; near t = 0 it is the executed chunk's fine detail. The returned
    term is 0 when no sample of the batch is below ``t_max``. The per-stage logging values always use
    every sample, so runs with different ``t_max`` log comparable numbers.
    """
    b, h, _ = a_hat.shape
    L = getattr(prior, "win_len", W)
    n = h - L + 1
    if stage.shape != (b, n) or valid.shape != (b, n):
        raise ValueError(f"stage/valid must be ({b}, {n}), got {tuple(stage.shape)} / {tuple(valid.shape)}")
    wins = a_hat.unfold(1, L, 1).permute(0, 1, 3, 2)  # (B, N, L, 7)
    col = colour.reshape(b, 1).expand(b, n)
    lp = prior.log_prob(wins.reshape(-1, L, ARM), stage.reshape(-1), col.reshape(-1)).reshape(b, n).float()
    t = time.float()
    w = ((1 - t) * (t < t_max).float())[:, None] * valid.float()
    aux = -(lp * w).sum() / w.sum().clamp_min(1e-6)
    info = {"prior_active_frac": float((t < t_max).float().mean())}
    with torch.no_grad():
        for s in stage.unique().tolist():
            m = (stage == s) & valid
            if m.any():
                info[f"prior_nll_s{s}"] = float(-lp[m].mean())
        info["prior_valid_frac"] = float(valid.float().mean())
    return aux, info
