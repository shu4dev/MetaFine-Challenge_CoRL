"""final_study/train_ctx_prior.py on the real ``PI0Pytorch.forward`` of lerobot 0.4.4, shrunk to fit a
laptop (about 6.5 GB RAM, ~1 min on CPU). Opt-in, and run it in its own pytest process because importing
the training script patches lerobot's pi0 module globally::

    RUN_PI0_TINY=1 pytest final_study/tests/test_train_hook_tiny_pi0.py

Stock ``transformers==4.57.0`` lacks openpi's patches, so the fixture fakes the version check and shims
RMSNorm's ``cond=`` argument and ``_gated_residual`` (pi0 never uses adaRMS; numerically a no-op), as in
Code_Jaemin/tests/test_aux_loss.py. The team's GPU env has the patched transformers and needs none of it.
"""

from __future__ import annotations

import importlib
import os
import sys
import types
from pathlib import Path

import pytest
import torch

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
T3_DEMOS = _REPO / "demos/CoRL/toggle_switch_table/mixed/lerobot"
# PI0_TINY_PRIOR picks another prior file, e.g. a hinge_spec prior (20-action windows)
PRIOR = Path(os.environ.get("PI0_TINY_PRIOR") or _REPO / "final_study/priors/t3_orig_stage_instr.npz")

pytestmark = [
    pytest.mark.skipif(os.environ.get("RUN_PI0_TINY") != "1", reason="set RUN_PI0_TINY=1 (~6.5 GB RAM)"),
    pytest.mark.skipif(not PRIOR.exists() or not (T3_DEMOS / "data").exists(),
                       reason="needs the T3 demos and final_study/fit_ctx_prior.py --name t3_orig"),
]
B, H, PAD = 2, 50, 32
LAMBDA = 0.5


@pytest.fixture(scope="module")
def hooked():
    import inspect

    from transformers.models.gemma import modeling_gemma as mg

    if "cond" not in inspect.signature(mg.GemmaRMSNorm.forward).parameters:  # stock transformers only
        fake = types.ModuleType("transformers.models.siglip.check")
        fake.check_whether_transformers_replace_is_installed_correctly = lambda: True
        sys.modules["transformers.models.siglip.check"] = fake
        import transformers.models.siglip as siglip

        siglip.check = fake
        mg.GemmaRMSNorm.forward = (lambda orig: lambda self, x, cond=None: (orig(self, x), None))(mg.GemmaRMSNorm.forward)
        mg._gated_residual = lambda x, y, gate: None if x is None or y is None else (x + y if gate is None else x + y * gate)

    from lerobot.policies.pi0 import modeling_pi0 as m
    from lerobot.policies.pi0.configuration_pi0 import PI0Config

    real = m.get_gemma_config
    m.get_gemma_config = lambda v: (
        m.GemmaConfig(width=2048, depth=1, mlp_dim=256, num_heads=8, num_kv_heads=1, head_dim=256)
        if v == "gemma_2b"
        else m.GemmaConfig(width=256, depth=1, mlp_dim=256, num_heads=8, num_kv_heads=1, head_dim=256))
    try:
        model = m.PI0Pytorch(PI0Config(dtype="float32", device="cpu"))
    finally:
        m.get_gemma_config = real

    os.environ.update(PRIOR_PATH=str(PRIOR), PRIOR_DATASET_ROOT=str(T3_DEMOS), PRIOR_LAMBDA=str(LAMBDA))
    hook = importlib.import_module("final_study.train_ctx_prior")
    return model, m, hook


def _policy_and_batch(model, m, hook):
    g = torch.Generator().manual_seed(0)
    images = [torch.rand(B, 3, 224, 224, generator=g) * 2 - 1]
    masks = [torch.ones(B, dtype=torch.bool)]
    actions = torch.randn(B, H, 8, generator=g)
    tokens = torch.zeros(B, 8, dtype=torch.long)
    tokens[0, 2] = hook.colour_from_tokens.__globals__["RED_TOKEN"]
    tokens[1, 2] = hook.colour_from_tokens.__globals__["BLUE_TOKEN"]
    first = hook.TABLE.last[0] + 1  # episode 1 starts here
    batch = {
        m.ACTION: actions,
        m.OBS_LANGUAGE_TOKENS: tokens,
        m.OBS_LANGUAGE_ATTENTION_MASK: torch.ones(B, 8, dtype=torch.bool),
        "index": torch.tensor([0, int(first) + 10]),
        "action_is_pad": torch.zeros(B, H, dtype=torch.bool),
    }
    cfg = types.SimpleNamespace(max_action_dim=PAD, output_features={m.ACTION: types.SimpleNamespace(shape=(8,))})
    policy = types.SimpleNamespace(model=model, config=cfg, training=True)
    policy._preprocess_images = lambda b: (images, masks)
    policy.prepare_state = lambda b: torch.zeros(B, PAD)
    policy.prepare_action = lambda b: m.pad_vector(b[m.ACTION], PAD)
    return policy, batch


def test_hooked_forward_adds_lambda_times_aux_and_backprops(hooked):
    model, m, hook = hooked
    policy, batch = _policy_and_batch(model, m, hook)
    model.train()
    model.zero_grad()
    loss, out = m.PI0Policy.forward(policy, batch)
    st = hook._stash
    assert {"noise", "time", "v"} <= set(st), "the stash hooks did not fire"
    actions = m.pad_vector(batch[m.ACTION], PAD)
    flow = (st["noise"] - actions - st["v"]).pow(2)[:, :, :8].mean()
    assert loss.item() == pytest.approx(flow.item() + LAMBDA * out["prior_nll"], rel=1e-4)
    assert out["prior_valid_frac"] == 1.0 and "prior_nll_s0" in out
    loss.backward()
    grad = model.action_out_proj.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_hook_is_inert_in_eval_mode(hooked):
    model, m, hook = hooked
    policy, batch = _policy_and_batch(model, m, hook)
    policy.training = False
    loss, out = m.PI0Policy.forward(policy, batch)
    assert "prior_nll" not in out
