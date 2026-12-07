"""Tests for ``Code_Jaemin.aux_loss``.

Fast tests use a stub model that mimics the parts of ``PI0Pytorch`` the hook relies on
(``sample_noise``, ``sample_time``, ``forward(..., noise, time)``, ``action_out_proj``).

``test_tiny_real_pi0_*`` run the real ``PI0Pytorch.forward`` of lerobot 0.4.4 on a shrunken config
(about 1B params, ~6.5 GB RAM, ~35 s). They are opt-in:

    RUN_PI0_TINY=1 pytest Code_Jaemin/tests/test_aux_loss.py

Stock ``transformers==4.57.0`` lacks openpi's adaRMS patches, so the test installs two in-process
shims (RMSNorm ``cond=`` argument and ``_gated_residual``). pi0 does not use adaRMS, so ``cond`` and
``gate`` are always ``None`` and the shims change nothing numerically.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Code_Jaemin.aux_loss import (  # noqa: E402
    AuxConfig,
    FlowCapture,
    MotionPriorAux,
    ProgressStageFn,
    denoised_estimate,
    install_prior_regularization,
    time_weight,
)
from Code_Jaemin.motion_features import FeatureSpec, motion_features  # noqa: E402
from Code_Jaemin.priors import ContextualPrior  # noqa: E402

B, H, PAD, J = 4, 50, 32, 7
SPEC = FeatureSpec()


def _smooth_chunks(n, seed=0, amp=0.05):
    """Calm joint-delta chunks: a slow random drift (cumulative sum of small steps, low-passed)."""
    g = torch.Generator().manual_seed(seed)
    steps = amp * torch.randn(n, H, J, generator=g)
    chunk = steps.cumsum(1)
    return chunk - chunk.mean(1, keepdim=True)


def _fitted_prior(context="none", head="gaussian"):
    feats = motion_features(_smooth_chunks(300), SPEC)
    zeros = torch.zeros(len(feats), dtype=torch.long)
    return ContextualPrior(head, context).fit(feats, zeros, zeros)


def _flow_batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    actions = torch.zeros(B, H, PAD)
    actions[:, :, :J] = torch.randn(B, H, J, generator=g)
    noise = torch.randn(B, H, PAD, generator=g)
    time = torch.tensor([0.02, 0.1, 0.4, 0.9])
    x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
    return actions, noise, time, x_t, noise - actions


# --- math -----------------------------------------------------------------


def test_denoised_estimate_recovers_actions_when_velocity_is_exact():
    actions, _noise, time, x_t, u_t = _flow_batch()
    assert torch.allclose(denoised_estimate(x_t, time, u_t), actions, atol=1e-5)


def test_denoised_estimate_error_scales_with_t_times_velocity_error():
    actions, _noise, time, x_t, u_t = _flow_batch()
    err = torch.randn_like(u_t)
    est = denoised_estimate(x_t, time, u_t + err)
    assert torch.allclose(est - actions, -time[:, None, None] * err, atol=1e-5)


def test_time_weight_ramps_to_zero_at_t_max():
    cfg = AuxConfig(t_max=0.5, t_power=1.0)
    w = time_weight(torch.tensor([0.0, 0.25, 0.5, 0.9]), cfg)
    assert w.tolist() == pytest.approx([1.0, 0.5, 0.0, 0.0])
    assert time_weight(torch.tensor([0.25]), AuxConfig(t_max=0.5, t_power=2.0)).item() == pytest.approx(0.25)


# --- MotionPriorAux ---------------------------------------------------------


def _aux(cfg=None, context="none"):
    mean = torch.full((8,), 0.02)
    std = torch.full((8,), 0.5)
    return MotionPriorAux(_fitted_prior(context), mean, std, cfg or AuxConfig(weight=1.0, t_max=0.5), SPEC), mean, std


def test_aux_matches_manual_pipeline_when_velocity_is_exact():
    aux, mean, std = _aux()
    actions, _noise, time, x_t, u_t = _flow_batch()
    stage = torch.zeros(B, dtype=torch.long)
    per_sample, info = aux(x_t, time, u_t, stage, stage)

    raw = actions[:, :, :J] * std[:J] + mean[:J]
    pen = aux.prior.penalty(motion_features(raw, SPEC), stage, stage)
    expected = time_weight(time, aux.cfg) * pen
    assert torch.allclose(per_sample, expected, rtol=1e-4, atol=1e-6)
    assert info["prior_active_frac"] == pytest.approx(0.75)  # t = 0.9 is beyond t_max


def test_aux_is_zero_and_gradient_free_beyond_t_max():
    aux, *_ = _aux()
    _a, _n, _t, x_t, u_t = _flow_batch()
    time = torch.full((B,), 0.8)
    v_t = u_t.clone().requires_grad_(True)
    per_sample, _ = aux(x_t, time, v_t, torch.zeros(B).long())
    assert per_sample.abs().sum() == 0
    per_sample.sum().backward()
    assert v_t.grad.abs().sum() == 0


def test_aux_gradient_reduces_penalty_of_a_rough_prediction():
    aux, *_ = _aux()
    _a, noise, _t, _x, _u = _flow_batch()
    time = torch.full((B,), 0.05)
    clean = torch.zeros(B, H, PAD)
    clean[:, :, :J] = 5.0 * torch.randn(B, H, J)  # far rougher than the calm demos the prior was fit on
    x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * clean
    v_t = (noise - clean).clone().requires_grad_(True)
    stage = torch.zeros(B).long()
    before, _ = aux(x_t, time, v_t, stage)
    before.sum().backward()
    with torch.no_grad():
        v_new = v_t - 0.05 * v_t.grad / (v_t.grad.norm() + 1e-9) * v_t.norm()
    after, _ = aux(x_t, time, v_new, stage)
    assert after.sum() < before.sum()


def test_prior_parameters_are_frozen():
    aux, *_ = _aux()
    assert all(not p.requires_grad for p in aux.prior.parameters())


# --- FlowCapture ------------------------------------------------------------


def test_flow_capture_records_only_while_active():
    model = types.SimpleNamespace(action_out_proj=nn.Linear(3, 3))
    capture = FlowCapture(model)
    x = torch.randn(2, 3)
    model.action_out_proj(x)  # inactive
    assert capture.v_t is None
    with capture:
        out = model.action_out_proj(x)
    assert capture.v_t is out
    model.action_out_proj(x * 2)  # e.g. checkpoint recomputation during backward
    assert capture.v_t is out
    capture.remove()


# --- ProgressStageFn --------------------------------------------------------


def test_progress_stage_fn_maps_chunk_centre_to_stage():
    fn = ProgressStageFn({0: 100, 1: 200}, n_stages=3, horizon=50)
    batch = {
        "frame_index": torch.tensor([0, 50, 75, 150]),
        "episode_index": torch.tensor([0, 0, 1, 1]),
        "task_index": torch.tensor([0, 1, 1, 0]),
    }
    stage, instr = fn(batch)
    # centre progress: 0.25, 0.75, 0.5, 1.0 (clamped)
    assert stage.tolist() == [0, 2, 1, 2]
    assert instr.tolist() == [0, 1, 1, 0]


# --- policy patching with a stub model ---------------------------------------


class _StubModel(nn.Module):
    """Same call surface as PI0Pytorch for the hook: noise/time arguments and an action_out_proj head."""

    def __init__(self):
        super().__init__()
        self.action_out_proj = nn.Linear(PAD, PAD)

    def sample_noise(self, shape, device):
        return torch.randn(shape, device=device)

    def sample_time(self, bsize, device):
        return torch.rand(bsize, device=device) * 0.999 + 0.001

    def forward(self, images, img_masks, lang_tokens, lang_masks, state, actions, noise=None, time=None):
        noise = self.sample_noise(actions.shape, actions.device) if noise is None else noise
        time = self.sample_time(actions.shape[0], actions.device) if time is None else time
        x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
        v_t = self.action_out_proj(x_t)
        return F.mse_loss(noise - actions, v_t, reduction="none")


def _stub_policy(model):
    from lerobot.policies.pi0 import modeling_pi0 as m

    policy = types.SimpleNamespace(model=model)
    policy.config = types.SimpleNamespace(output_features={m.ACTION: types.SimpleNamespace(shape=(8,))})
    policy._preprocess_images = lambda batch: ([], [])
    policy.prepare_state = lambda batch: batch["observation.state"]
    policy.prepare_action = lambda batch: F.pad(batch[m.ACTION], (0, PAD - batch[m.ACTION].shape[-1]))
    return policy, m


def _stub_batch(m):
    g = torch.Generator().manual_seed(0)
    return {
        m.ACTION: torch.randn(B, H, 8, generator=g),
        "observation.state": torch.randn(B, PAD, generator=g),
        m.OBS_LANGUAGE_TOKENS: torch.zeros(B, 4).long(),
        m.OBS_LANGUAGE_ATTENTION_MASK: torch.ones(B, 4, dtype=torch.bool),
    }


def _stage_zero(_batch):
    return torch.zeros(B).long(), torch.zeros(B).long()


def test_install_with_zero_weight_reproduces_the_original_loss():
    torch.manual_seed(1)
    model = _StubModel()
    policy, m = _stub_policy(model)
    batch = _stub_batch(m)
    aux, *_ = _aux(AuxConfig(weight=0.0))

    torch.manual_seed(7)
    noise = model.sample_noise((B, H, PAD), "cpu")
    time = model.sample_time(B, "cpu")
    original = model.forward(None, None, None, None, None, policy.prepare_action(batch), noise=noise, time=time)
    original = original[:, :, :8].mean()

    install_prior_regularization(policy, aux, _stage_zero)
    torch.manual_seed(7)
    loss, info = policy.forward(batch)
    assert loss.item() == pytest.approx(original.item(), rel=1e-6)
    assert info["loss"] == pytest.approx(info["imitation_loss"], rel=1e-6)


def test_install_adds_prior_term_and_gradient_reaches_the_head():
    torch.manual_seed(1)
    model = _StubModel()
    policy, m = _stub_policy(model)
    batch = _stub_batch(m)
    aux, *_ = _aux(AuxConfig(weight=1.0, t_max=1.0))
    install_prior_regularization(policy, aux, _stage_zero)

    torch.manual_seed(7)
    loss, info = policy.forward(batch)
    assert loss.item() > info["imitation_loss"]
    assert info["prior_loss"] > 0 and 0 < info["prior_active_frac"] <= 1
    loss.backward()
    with_prior = model.action_out_proj.weight.grad.clone()

    model.zero_grad()
    aux.cfg.weight = 0.0
    torch.manual_seed(7)
    policy.forward(batch)[0].backward()
    assert not torch.allclose(with_prior, model.action_out_proj.weight.grad)


def test_install_reduction_none_returns_per_sample_losses():
    model = _StubModel()
    policy, m = _stub_policy(model)
    aux, *_ = _aux(AuxConfig(weight=1.0, t_max=1.0))
    install_prior_regularization(policy, aux, _stage_zero)
    per_sample, _ = policy.forward(_stub_batch(m), reduction="none")
    assert per_sample.shape == (B,)


# --- real PI0Pytorch (opt-in) -----------------------------------------------

tiny = pytest.mark.skipif(os.environ.get("RUN_PI0_TINY") != "1", reason="set RUN_PI0_TINY=1 (about 6.5 GB RAM, ~35 s)")


@pytest.fixture(scope="module")
def tiny_pi0():
    fake = types.ModuleType("transformers.models.siglip.check")
    fake.check_whether_transformers_replace_is_installed_correctly = lambda: True
    sys.modules["transformers.models.siglip.check"] = fake
    import transformers.models.siglip as siglip
    from transformers.models.gemma import modeling_gemma as mg

    siglip.check = fake
    orig_norm = mg.GemmaRMSNorm.forward
    mg.GemmaRMSNorm.forward = lambda self, x, cond=None: (orig_norm(self, x), None)
    mg._gated_residual = lambda x, y, gate: None if x is None or y is None else (x + y if gate is None else x + y * gate)

    from lerobot.policies.pi0 import modeling_pi0 as m
    from lerobot.policies.pi0.configuration_pi0 import PI0Config

    real = m.get_gemma_config
    m.get_gemma_config = lambda v: (
        m.GemmaConfig(width=2048, depth=1, mlp_dim=256, num_heads=8, num_kv_heads=1, head_dim=256)
        if v == "gemma_2b"
        else m.GemmaConfig(width=256, depth=1, mlp_dim=256, num_heads=8, num_kv_heads=1, head_dim=256)
    )
    try:
        model = m.PI0Pytorch(PI0Config(dtype="float32", device="cpu"))
    finally:
        m.get_gemma_config = real
    yield model, m
    mg.GemmaRMSNorm.forward = orig_norm


def _real_inputs(model):
    g = torch.Generator().manual_seed(0)
    images = [torch.rand(B, 3, 224, 224, generator=g) * 2 - 1]
    masks = [torch.ones(B, dtype=torch.bool)]
    tokens = torch.randint(0, 1000, (B, 8), generator=g)
    tmask = torch.ones(B, 8, dtype=torch.bool)
    state = torch.randn(B, PAD, generator=g)
    actions = torch.zeros(B, H, PAD)
    actions[:, :, :8] = torch.randn(B, H, 8, generator=g)
    return images, masks, tokens, tmask, state, actions


@tiny
def test_tiny_real_pi0_capture_matches_the_models_own_loss(tiny_pi0):
    model, _m = tiny_pi0
    images, masks, tokens, tmask, state, actions = _real_inputs(model)
    noise = model.sample_noise(actions.shape, "cpu")
    time = model.sample_time(B, "cpu")
    capture = FlowCapture(model)
    with capture:
        losses = model.forward(images, masks, tokens, tmask, state, actions, noise=noise, time=time)
    capture.remove()
    assert capture.v_t is not None and capture.v_t.shape == actions.shape
    # losses == (u_t - v_t)^2 only if the hook captured the very v_t the loss used.
    assert torch.allclose(losses, (noise - actions - capture.v_t).pow(2), atol=1e-5)
    # And the identity a_hat = x_t - t * v_t holds with the model's own x_t, u_t.
    x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
    assert torch.allclose(denoised_estimate(x_t, time, noise - actions), actions, atol=1e-5)


@tiny
def test_tiny_real_pi0_capture_survives_gradient_checkpointing(tiny_pi0):
    """The README trains with ``gradient_checkpointing=true``: the checkpoint re-runs
    ``action_out_proj`` during backward and must not corrupt the captured ``v_t`` or the grads."""
    model, _m = tiny_pi0
    images, masks, tokens, tmask, state, actions = _real_inputs(model)
    model.train()
    model.gradient_checkpointing_enable()
    try:
        noise = model.sample_noise(actions.shape, "cpu")
        time = model.sample_time(B, "cpu")
        capture = FlowCapture(model)
        with capture:
            losses = model.forward(images, masks, tokens, tmask, state, actions, noise=noise, time=time)
        v_t = capture.v_t
        assert v_t is not None and v_t.requires_grad
        assert torch.allclose(losses, (noise - actions - v_t).pow(2), atol=1e-5)

        aux, *_ = _aux(AuxConfig(weight=1.0, t_max=1.0))
        x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
        prior_term, _ = aux(x_t, time, v_t, torch.zeros(B).long())
        model.zero_grad()
        (losses[:, :, :8].mean() + prior_term.mean()).backward()
        after_backward = capture.v_t  # backward re-ran action_out_proj; the stored tensor must be untouched
        capture.remove()
        assert after_backward is v_t
        grad = model.action_out_proj.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    finally:
        model.gradient_checkpointing_disable()
        model.eval()


@tiny
def test_tiny_real_pi0_end_to_end_backward_through_installed_policy(tiny_pi0):
    model, m = tiny_pi0
    images, masks, tokens, tmask, state, actions = _real_inputs(model)
    policy = types.SimpleNamespace(model=model)
    policy.config = types.SimpleNamespace(output_features={m.ACTION: types.SimpleNamespace(shape=(8,))})
    policy._preprocess_images = lambda batch: (images, masks)
    policy.prepare_state = lambda batch: state
    policy.prepare_action = lambda batch: actions
    batch = {m.OBS_LANGUAGE_TOKENS: tokens, m.OBS_LANGUAGE_ATTENTION_MASK: tmask}

    aux, *_ = _aux(AuxConfig(weight=1.0, t_max=1.0))
    capture = install_prior_regularization(policy, aux, _stage_zero)
    model.zero_grad()
    loss, info = policy.forward(batch)
    loss.backward()
    capture.remove()
    assert torch.isfinite(loss) and info["prior_loss"] > 0
    grad = model.action_out_proj.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
