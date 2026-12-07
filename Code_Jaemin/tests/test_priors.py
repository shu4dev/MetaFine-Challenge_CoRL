"""CPU tests for ``Code_Jaemin.priors``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from Code_Jaemin.priors import ContextualPrior, GaussianHead, GMMHead, QuantileHingeHead  # noqa: E402

F = 4


def _blob(n=400, shift=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, F, generator=g) + shift


@pytest.mark.parametrize("head_cls", [GaussianHead, QuantileHingeHead, GMMHead])
def test_head_penalises_far_points_more_than_typical_ones(head_cls):
    head = head_cls()
    head.fit(_blob())
    typical = head.penalty(_blob(200, seed=1)).mean()
    far = head.penalty(_blob(200, shift=6.0, seed=2)).mean()
    assert far > typical


@pytest.mark.parametrize("head_cls", [GaussianHead, QuantileHingeHead, GMMHead])
def test_head_penalty_shape_finite_and_differentiable(head_cls):
    head = head_cls()
    head.fit(_blob())
    x = _blob(8, shift=3.0, seed=3).requires_grad_(True)
    pen = head.penalty(x)
    assert pen.shape == (8,) and torch.isfinite(pen).all()
    pen.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_gaussian_penalty_is_about_half_on_its_own_training_data():
    head = GaussianHead(shrinkage=0.0)
    x = _blob(5000)
    head.fit(x)
    # E[0.5 * m^2 / F] = 0.5 for a Gaussian fitted to its own samples.
    assert head.penalty(x).mean().item() == pytest.approx(0.5, abs=0.03)


def test_hinge_is_one_sided():
    head = QuantileHingeHead(q=0.9)
    x = _blob()
    head.fit(x)
    assert head.penalty(x.mean(0, keepdim=True) - 10.0).item() == 0.0  # smoother than demos: free
    assert head.penalty(x.mean(0, keepdim=True) + 10.0).item() > 0.0  # rougher: penalised


def test_gmm_beats_gaussian_on_bimodal_data():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(300, F, generator=g) - 4.0
    b = torch.randn(300, F, generator=g) + 4.0
    x = torch.cat([a, b])
    between = torch.zeros(1, F)  # sits in the empty middle
    gmm, gauss = GMMHead(k=2), GaussianHead()
    gmm.fit(x), gauss.fit(x)
    assert gmm.penalty(between).item() > gmm.penalty(a[:1]).item() + 1.0  # GMM knows the middle is empty
    assert gauss.penalty(between).item() < gauss.penalty(a[:1]).item() + 1.0  # Gaussian does not


def _two_context_data():
    """Stage 0 is calm around 0, stage 1 is energetic around 5."""
    x = torch.cat([_blob(200, 0.0, 1), _blob(200, 5.0, 2)])
    stage = torch.cat([torch.zeros(200), torch.ones(200)]).long()
    instr = torch.zeros(400).long()
    return x, stage, instr


def test_context_matters_for_stage_prior_but_not_for_context_free():
    x, stage, instr = _two_context_data()
    probe = torch.full((1, F), 5.0)  # normal in stage 1, extreme in stage 0
    s0, s1 = torch.tensor([0]), torch.tensor([1])
    with_stage = ContextualPrior("gaussian", "stage").fit(x, stage, instr)
    assert with_stage.penalty(probe, s0).item() > 10 * with_stage.penalty(probe, s1).item()
    no_ctx = ContextualPrior("gaussian", "none").fit(x, stage, instr)
    assert no_ctx.penalty(probe, s0).item() == pytest.approx(no_ctx.penalty(probe, s1).item())


def test_resolve_falls_back_to_coarser_heads():
    x, stage, instr = _two_context_data()
    instr[:5] = 1  # instruction 1 has only 5 chunks in stage 0: below min_samples
    prior = ContextualPrior("gaussian", "stage_instr", min_samples=30).fit(x, stage, instr)
    assert prior.resolve(0, 1) == "s0"  # too few samples -> stage head
    assert prior.resolve(0, 0) == "s0_i0"
    assert prior.resolve(7, 0) == "all"  # unseen stage -> global head
    assert prior.resolve(1, None) == "s1"
    stage_only = ContextualPrior("gaussian", "stage").fit(x, stage, instr)
    assert stage_only.resolve(0, 0) == "s0"  # instruction is ignored in the no-language ablation


def test_penalty_handles_mixed_batches_in_order():
    x, stage, instr = _two_context_data()
    prior = ContextualPrior("gaussian", "stage").fit(x, stage, instr)
    batch = torch.stack([torch.full((F,), 0.0), torch.full((F,), 5.0)])
    mixed = prior.penalty(batch, torch.tensor([0, 1]))
    separate = torch.cat([prior.penalty(batch[:1], torch.tensor([0])), prior.penalty(batch[1:], torch.tensor([1]))])
    assert torch.allclose(mixed, separate)


def test_save_and_load_roundtrip(tmp_path):
    x, stage, instr = _two_context_data()
    prior = ContextualPrior("gmm", "stage", k=2).fit(x, stage, instr)
    prior.save(tmp_path / "p.pt")
    loaded = ContextualPrior.load(tmp_path / "p.pt")
    assert torch.allclose(prior.penalty(x[:20], stage[:20]), loaded.penalty(x[:20], stage[:20]))


def test_invalid_arguments_and_unfitted_prior():
    with pytest.raises(ValueError):
        ContextualPrior("nope")
    with pytest.raises(ValueError):
        ContextualPrior("gaussian", "nope")
    with pytest.raises(RuntimeError):
        ContextualPrior("gaussian").penalty(torch.zeros(1, F), torch.zeros(1).long())
