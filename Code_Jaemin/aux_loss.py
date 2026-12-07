"""Motion-prior auxiliary loss for LeRobot's pi0 flow-matching training (module D).

pi0 learns a velocity field, not actions. In ``PI0Pytorch.forward`` (lerobot 0.4.4)

    x_t = t * noise + (1 - t) * actions        u_t = noise - actions        loss = (u_t - v_t)^2

so an estimate of the clean action chunk from the prediction ``v_t`` is

    a_hat = x_t - t * v_t        (equals ``actions`` exactly when v_t == u_t)

``a_hat`` is trustworthy only at small ``t``. pi0 samples ``t ~ Beta(1.5, 1)`` (mass near t=1), so
the prior term is weighted by ``w(t) = (1 - t / t_max)^p`` for ``t < t_max`` and 0 otherwise.

Pipeline per training step:

    a_hat (normalised, 32-d padded)  ->  first 7 joint dims  ->  un-normalise with the dataset
    stats (MEAN_STD, ``a * std + mean``)  ->  ``motion_features``  ->  ``prior.penalty``  ->  w(t)

``install_prior_regularization`` patches a ``PI0Policy`` instance so ``policy.forward`` returns
``imitation + weight * prior`` without copying ``PI0Pytorch.forward``: ``model.forward`` accepts
``noise`` and ``time``, so we draw them ourselves, and a forward hook on ``action_out_proj``
captures ``v_t``. Use it from a custom training loop (``lerobot-train`` builds the policy itself).
"""

from __future__ import annotations

import types
from dataclasses import dataclass

import torch
from torch import nn

from Code_Jaemin.motion_features import FeatureSpec, motion_features
from Code_Jaemin.priors import ContextualPrior

JOINT_DIMS = 7


@dataclass
class AuxConfig:
    weight: float = 0.1  # lambda on the prior term
    t_max: float = 0.5  # noise levels above this get zero weight
    t_power: float = 1.0  # w(t) = (1 - t / t_max) ** t_power


def denoised_estimate(x_t: torch.Tensor, time: torch.Tensor, v_t: torch.Tensor) -> torch.Tensor:
    """Clean-action estimate ``x_t - t * v_t``; ``time`` is ``(B,)``."""
    return x_t - time[:, None, None] * v_t


def time_weight(time: torch.Tensor, cfg: AuxConfig) -> torch.Tensor:
    return torch.clamp(1.0 - time / cfg.t_max, min=0.0).pow(cfg.t_power)


class MotionPriorAux(nn.Module):
    """Per-sample prior penalty on the denoised action estimate."""

    def __init__(
        self,
        prior: ContextualPrior,
        action_mean: torch.Tensor,
        action_std: torch.Tensor,
        cfg: AuxConfig | None = None,
        spec: FeatureSpec | None = None,
    ):
        super().__init__()
        self.prior = prior
        self.cfg = cfg or AuxConfig()
        self.spec = spec or FeatureSpec()
        self.register_buffer("mean", action_mean[:JOINT_DIMS].float().clone())
        self.register_buffer("std", action_std[:JOINT_DIMS].float().clone())
        for p in self.prior.parameters():
            p.requires_grad_(False)  # the prior is frozen; gradients only flow to the actions

    def forward(self, x_t, time, v_t, stage, instr=None) -> tuple[torch.Tensor, dict]:
        """Returns ``(per_sample_loss (B,), info)``; ``per_sample_loss`` already includes ``cfg.weight``."""
        a_hat = denoised_estimate(x_t.float(), time.float(), v_t.float())[:, :, :JOINT_DIMS]
        a_raw = a_hat * self.std + self.mean
        feats = motion_features(a_raw, self.spec)
        pen = self.prior.penalty(feats, stage, instr)
        w = time_weight(time.float(), self.cfg)
        per_sample = self.cfg.weight * w * pen
        info = {
            "prior_penalty": pen.detach().mean().item(),
            "prior_active_frac": (w > 0).float().mean().item(),
            "prior_loss": per_sample.detach().mean().item(),
        }
        return per_sample, info


class FlowCapture:
    """Records the output of ``model.action_out_proj`` (= ``v_t``) while active.

    Active only inside ``with capture:`` so that gradient-checkpoint recomputation during
    ``backward`` cannot overwrite the stored tensor.
    """

    def __init__(self, model: nn.Module):
        self.v_t: torch.Tensor | None = None
        self._active = False
        self._handle = model.action_out_proj.register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output):
        if self._active:
            self.v_t = output

    def __enter__(self):
        self.v_t, self._active = None, True
        return self

    def __exit__(self, *exc):
        self._active = False

    def remove(self) -> None:
        self._handle.remove()


class ProgressStageFn:
    """Maps a training batch to ``(stage, instr)`` using episode progress as the stage proxy.

    Needs ``frame_index``, ``episode_index`` and ``task_index`` in the batch (LeRobotDataset adds them).
    ``episode_lengths`` maps ``episode_index -> number of frames``. The chunk centre is
    ``frame_index + horizon / 2``.
    """

    def __init__(self, episode_lengths: dict[int, int], n_stages: int = 3, horizon: int = 50):
        self.lengths, self.n_stages, self.horizon = episode_lengths, n_stages, horizon

    def __call__(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        frame = batch["frame_index"].flatten().long().cpu()
        episode = batch["episode_index"].flatten().long().cpu()
        length = torch.tensor([self.lengths[int(e)] for e in episode], dtype=torch.float32)
        progress = (frame.float() + self.horizon / 2) / length
        stage = torch.clamp((progress * self.n_stages).long(), 0, self.n_stages - 1)
        instr = batch["task_index"].flatten().long().cpu()
        return stage, instr


def install_prior_regularization(policy, aux: MotionPriorAux, stage_fn) -> FlowCapture:
    """Patch ``policy.forward`` to add the prior term. Returns the capture (call ``.remove()`` to undo the hook).

    The patched ``forward`` mirrors ``PI0Policy.forward`` (lerobot 0.4.4) and reports the extra
    terms in the returned ``loss_dict``. Re-check it against the installed lerobot version.
    """
    from lerobot.policies.pi0 import modeling_pi0 as m

    capture = FlowCapture(policy.model)

    def forward(self, batch, reduction: str = "mean"):
        images, img_masks = self._preprocess_images(batch)
        lang_tokens = batch[m.OBS_LANGUAGE_TOKENS]
        lang_masks = batch[m.OBS_LANGUAGE_ATTENTION_MASK]
        state = self.prepare_state(batch)
        actions = self.prepare_action(batch)

        noise = self.model.sample_noise(actions.shape, actions.device)
        time = self.model.sample_time(actions.shape[0], actions.device)
        with capture:
            losses = self.model.forward(images, img_masks, lang_tokens, lang_masks, state, actions, noise=noise, time=time)
        v_t = capture.v_t
        if v_t is None:
            raise RuntimeError("action_out_proj did not run; cannot recover v_t")
        x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * actions

        stage, instr = stage_fn(batch)
        prior_per_sample, info = aux(x_t, time, v_t, stage.to(x_t.device), instr.to(x_t.device))

        original_action_dim = self.config.output_features[m.ACTION].shape[0]
        losses = losses[:, :, :original_action_dim]
        imitation = losses.mean(dim=(1, 2))  # (B,)
        total = imitation + prior_per_sample
        loss_dict = {"loss_per_dim": losses.mean(dim=[0, 1]).detach().cpu().numpy().tolist(), **info}
        loss_dict["imitation_loss"] = imitation.detach().mean().item()
        loss_dict["loss"] = total.detach().mean().item()
        if reduction == "none":
            return total, loss_dict
        return total.mean(), loss_dict

    policy.forward = types.MethodType(forward, policy)
    return capture
