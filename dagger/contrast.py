"""Colour-word contrastive loss (gmm_test/contrast/train_contrast.py), optionally restricted to the targets that depend
on the instruction (CONTRAST_DIVERGE) and to the first CONTRAST_DIMS action dimensions. Imported by dagger/train.py
when T3_CONTRAST and either of them is set; patches PI0Policy.forward. With neither, it is the teammate's loss
(padded steps excluded).

The teammate's loss asks every sample's flow-matching loss with red <-> blue swapped in the prompt (L_wrong) to be
at least CONTRAST_MARGIN above the loss with the right word (L_right). In a look demo the motion is the same for
both words until the expert leaves the look pose (look/expert.py), so on those targets the demanded gap cannot be
had from the observation, and t3_lookc lost motor precision. Here both losses are averaged only over the chunk
steps whose target frame is at or after the episode's diverge frame (look/contrast_mask.py, t3_diverge.json), and
not padded:

    m[b, k]  = index_b + k >= diverge_index[episode_b]  and not action_is_pad[b, k]
    n_b      = sum_k m
    gap_b    = sum_k m (L_wrong - L_right.detach()) / n_b
    term     = CONTRAST_LAMBDA * sum_b (n_b / H) relu(CONTRAST_MARGIN - gap_b) / B

So each masked step must show the same mean gap as in the unmasked loss, and no target element weighs more than
there (1 / (H * action dims)). Without the n_b / H weight (first t3_lookm), a sample whose chunk only just reaches
the diverge frame put its whole hinge on 1-2 tiny steps, up to 50 x the gradient per element, and training diverged
(grad norm 0.4 at step 100 vs 0.05 unmasked, main loss 2-50). Samples without masked steps get no contrast. The main
loss is lerobot's, unchanged.
CONTRAST_DIMS=7 compares the arm joints only. t3_lookc reopened its gripper on the way to the slider in 52 % of its
test episodes (B0 1 %, t3_look12k 0 %; the demos never reopen it): flipping the +-1 gripper command is the cheapest
way to make the wrong word's loss high. (Latching the gripper closed at evaluation did not raise lookc's SR, so the
reopening is not what makes it miss the lever; look/README.md.) Without CONTRAST_DIVERGE
every non-padded step is compared.

CONTRAST_LOG gets: step, loss, L_right, L_wrong (both over the masked steps and compared dims), term, share of masked
steps, and the gripper's own gap L_wrong - L_right over the masked steps (logged whether or not it is compared).
"""
from __future__ import annotations

import json
import os

import torch

from lerobot.policies.pi0 import modeling_pi0 as M
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

RED, BLUE = 3118, 3868          # PaliGemma token ids of " red" / " blue" (as gmm_test/contrast)
MARGIN = float(os.environ.get("CONTRAST_MARGIN", "0.05"))
LAMBDA = float(os.environ.get("CONTRAST_LAMBDA", "1"))
LOG = os.environ.get("CONTRAST_LOG")
DIVERGE = (torch.tensor(json.load(open(os.environ["CONTRAST_DIVERGE"]))["diverge_index"], dtype=torch.long)
           if os.environ.get("CONTRAST_DIVERGE") else None)
DIMS = int(os.environ["CONTRAST_DIMS"]) if os.environ.get("CONTRAST_DIMS") else None
GRIPPER = 7
_step = [0]
_forward = M.PI0Policy.forward


def contrast_mask(index: torch.Tensor, episode: torch.Tensor, horizon: int, pad: torch.Tensor | None) -> torch.Tensor:
    """(B, horizon) bool: chunk step k of sample b targets a frame whose demonstrated motion depends on the word
    (every step without CONTRAST_DIVERGE), and is not padding."""
    if DIVERGE is None:
        m = torch.ones(len(index), horizon, dtype=torch.bool, device=index.device)
    else:
        div = DIVERGE.to(index.device)[episode.long()]
        m = index.long()[:, None] + torch.arange(horizon, device=index.device)[None] >= div[:, None]
    return m & ~pad.bool() if pad is not None else m


def masked_term(l_right: torch.Tensor, l_wrong: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """l_*: (B, H) per-step losses; the scalar hinge, each sample weighted by its share of masked steps."""
    mf = m.float()
    n = mf.sum(1)
    gap = ((l_wrong - l_right.detach()) * mf).sum(1) / n.clamp(min=1)
    return (torch.relu(MARGIN - gap) * n / m.shape[1]).sum() / len(n)


def swap_colour(tok: torch.Tensor) -> torch.Tensor:
    has = (tok == RED).any(1) & ~(tok == BLUE).any(1) | (tok == BLUE).any(1) & ~(tok == RED).any(1)
    assert has.all(), "every instruction must contain exactly one of red / blue"
    swapped = tok.clone()
    swapped[tok == RED] = BLUE
    swapped[tok == BLUE] = RED
    return swapped


def forward(self, batch, reduction="mean"):
    if not self.training:
        return _forward(self, batch, reduction)
    images, img_masks = self._preprocess_images(batch)
    tok, lmask = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    state, actions = self.prepare_state(batch), self.prepare_action(batch)
    noise = self.model.sample_noise(actions.shape, actions.device)
    time = self.model.sample_time(actions.shape[0], actions.device)
    d = self.config.output_features[ACTION].shape[0]
    # as lerobot's PI0Policy.forward, with the noise and time kept for the swapped pass
    losses = self.model.forward(images, img_masks, tok, lmask, state, actions, noise=noise, time=time)[:, :, :d]
    out = {"loss_per_dim": losses.mean(dim=[0, 1]).detach().cpu().numpy().tolist()}
    loss = losses.mean((1, 2)) if reduction == "none" else losses.mean()
    out["loss"] = losses.mean().item()

    m = contrast_mask(batch["index"], batch["episode_index"], losses.shape[1], batch.get(f"{ACTION}_is_pad"))
    k = DIMS or d
    l_right = losses.detach()[:, :, :k].mean(2)
    grip_gap = float("nan")
    if m.any():
        wrong = self.model.forward(images, img_masks, swap_colour(tok), lmask, state, actions,
                                   noise=noise, time=time)[:, :, :d]
        l_wrong = wrong[:, :, :k].mean(2)
        term = masked_term(l_right, l_wrong, m)
        if d > GRIPPER:
            mf = m.float()
            grip_gap = (((wrong[:, :, GRIPPER].detach() - losses.detach()[:, :, GRIPPER]) * mf).sum()
                        / mf.sum()).item()
        if LAMBDA > 0 and term.requires_grad:
            (LAMBDA * term).backward()   # separate graph: its gradients add to the main loss's in the optimizer step
    else:
        l_wrong, term = l_right, torch.zeros((), device=losses.device)
    out["contrast"] = term.item()
    _step[0] += 1
    if LOG:
        mf = m.float()
        n = mf.sum().clamp(min=1)
        with open(LOG, "a") as f:
            f.write(f"{_step[0]},{out['loss']:.6f},{(l_right * mf).sum().item() / n.item():.6f},"
                    f"{(l_wrong.detach() * mf).sum().item() / n.item():.6f},{term.item():.6f},"
                    f"{mf.mean().item():.4f},{grip_gap:.6f}\n")
    return loss, out


M.PI0Policy.forward = forward
