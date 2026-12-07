"""Stages, the conditional prior and the prior loss. Fast; the real-demo tests skip without demos.

    pytest final_study/tests/test_prior.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

from final_study.ctx_prior import (ConditionalMotionPrior, StageTable, candidate_keys, color_of,  # noqa: E402
                                   demo_windows, fit_conditional, fit_gmm, fit_motion_prior,
                                   load_demo_episodes)
from final_study.prior_loss import (BLUE_TOKEN, RED_TOKEN, colour_from_tokens, denoised_chunk,  # noqa: E402
                                    prior_aux, window_valid)
from final_study.stages import PAUSE_STAGE, first_close, look_pause_stages, step_stages  # noqa: E402
from gmm_test.prior import W  # noqa: E402

T3_DEMOS = _REPO / "demos/CoRL/toggle_switch_table/mixed/lerobot"
needs_demos = pytest.mark.skipif(not (T3_DEMOS / "data").exists(), reason="T3 demos not downloaded")


def _toy_episode(n_approach=20, n_pause=5, n_push=15, n_idle=10, amp=0.3):
    t = n_approach + n_pause + n_push + n_idle
    a = np.zeros((t, 8))
    a[:n_approach, :7] = amp * np.sin(np.linspace(0, np.pi, n_approach))[:, None]
    s = n_approach + n_pause
    a[s:s + n_push, :7] = 0.5 * amp * np.sin(np.linspace(0, np.pi, n_push + 2)[1:-1])[:, None]
    a[:, 7] = 1.0
    a[n_approach:, 7] = -1.0
    return a


# ---------------------------------------------------------------- stages

def test_step_stages_on_a_toy_demo():
    a = _toy_episode()
    st = step_stages(a)
    assert first_close(a) == 20
    assert (st[:20] == 0).all()
    assert (st[20:40] == 1).all()  # close, stop, push
    assert (st[40:] == 2).all()    # still tail


def test_step_stages_never_closing_is_all_approach():
    a = _toy_episode()
    a[:, 7] = 1.0
    assert (step_stages(a) == 0).all()


def test_look_pause_stages_marks_only_the_long_still_run_in_the_closed_stage():
    # approach (open, moving), close + 25 still (the look pause), move 10, still 2, push 10, still tail 15
    a = np.zeros((20 + 25 + 10 + 2 + 10 + 15, 8))
    a[:20, :7] = 0.3
    a[20:, 7] = -1.0
    a[45:55, :7] = 0.2
    a[57:67, :7] = 0.2
    st = look_pause_stages(a)
    ref = step_stages(a)
    assert (st[20:45] == PAUSE_STAGE).all()                 # the pause
    assert (st[45:67] == 1).all()                           # moving + the 2-step stop stay stage 1
    assert (st[:20] == 0).all() and (st[67:] == 2).all()    # approach and still tail unchanged
    assert ((st == PAUSE_STAGE) | (st == ref)).all()
    a2 = a.copy()
    a2[25:45, :7] = 0.2                                     # a 5-step stop is no pause
    assert (look_pause_stages(a2) == step_stages(a2)).all()


@needs_demos
def test_step_stages_on_the_t3_demos():
    eps = load_demo_episodes(T3_DEMOS)
    fr = np.array([[np.mean(step_stages(e.actions) == k) for k in range(3)] for e in eps])
    assert len(eps) == 200
    assert 0.3 < fr[:, 0].mean() < 0.5 and fr[:, 1].mean() > 0.2 and fr[:, 2].mean() > 0.2
    assert (fr[:, 2] == 0).sum() <= 10  # nearly every demo ends still


# ---------------------------------------------------------------- context keys

def test_color_and_keys():
    assert color_of("Toggle the red switch on the table") == 0
    assert color_of("Toggle the blue switch on the table") == 1
    assert color_of("Toggle the switch") == -1
    assert candidate_keys("none", 2, 1) == ["all"]
    assert candidate_keys("stage", 2, 1) == ["s2", "all"]
    assert candidate_keys("stage_instr", 2, 1) == ["s2_blue", "s2", "all"]
    assert candidate_keys("stage_instr", 0, -1) == ["s0", "all"]


# ---------------------------------------------------------------- GMM fitting

def test_fit_gmm_separates_two_clusters():
    rng = np.random.default_rng(0)
    z = np.concatenate([rng.normal(-3, 0.5, (400, 2)), rng.normal(3, 0.5, (400, 2))])
    w, means, _covs, ll = fit_gmm(z, 2)
    assert np.allclose(sorted(means[:, 0]), [-3, 3], atol=0.2)
    assert np.allclose(w, 0.5, atol=0.05)
    _w1, _m1, _c1, ll1 = fit_gmm(z, 1)
    assert ll > ll1


def _windows_with_context(n=1500, seed=0):
    """Stage 0 = large smooth motion, stage 1 = small rough motion; colour has no effect."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, W)[None, :, None]
    big = 0.3 * np.sin(np.pi * t + rng.uniform(0, 1, (n, 1, 7))) + 0.002 * rng.normal(size=(n, W, 7))
    small = 0.02 * rng.normal(size=(n, W, 7))
    win = np.concatenate([big, small])
    stage = np.repeat([0, 1], n)
    color = rng.integers(0, 2, 2 * n)
    episode = np.arange(2 * n) // 10
    return {"win": win, "stage": stage, "color": color, "episode": episode}


def test_stage_conditioning_beats_context_free_on_held_out_windows():
    data = _windows_with_context()
    train = data["episode"] % 5 != 0
    va = torch.as_tensor(data["win"][~train])
    lls = {}
    for ctx in ("none", "stage", "stage_instr"):
        prior, _ = fit_conditional(data, train, ctx, min_windows=100, ks=(1, 2))
        lls[ctx] = prior.log_prob(va, data["stage"][~train], data["color"][~train], raw=True).mean().item()
    assert lls["stage"] > lls["none"] + 1.0
    assert lls["stage_instr"] < lls["stage"] + 0.5  # the colour carries nothing here


def test_conditional_prior_save_load_and_fallback(tmp_path):
    data = _windows_with_context(600)
    train = np.ones(len(data["win"]), bool)
    prior, info = fit_conditional(data, train, "stage_instr", min_windows=400, ks=(1,))
    assert "s0" in prior.priors and "s0_red" not in prior.priors  # ~300 per colour < 400: fell back
    assert "skipped" in info["s0_red"]
    assert prior.key(0, 0) == "s0" and prior.key(5, 1) == "all"
    path = tmp_path / "p.npz"
    prior.save(path, meta={"note": "x"})
    back = ConditionalMotionPrior.load(path)
    win = torch.as_tensor(data["win"][:50])
    st, co = data["stage"][:50], data["color"][:50]
    assert torch.allclose(prior.log_prob(win, st, co), back.log_prob(win, st, co))
    assert back.context == "stage_instr" and back.meta["note"] == "x"


def test_std_floor_keeps_still_windows_finite():
    still = np.zeros((800, W, 7))
    prior, _ = fit_motion_prior(still, still[:50], ks=(1,))
    lp = prior.log_prob(torch.as_tensor(still[:5]))
    assert torch.isfinite(lp).all()


# ---------------------------------------------------------------- hinge prior

def _smooth_windows(n=600, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, W)[None, :, None]
    return 0.2 * np.sin(np.pi * t + rng.uniform(0, 1, (n, 1, 7))) + 0.001 * rng.normal(size=(n, W, 7))


def test_hinge_is_zero_below_threshold_positive_above_and_ignores_speed():
    from final_study.ctx_prior import fit_hinge

    ref = _smooth_windows()
    head, info = fit_hinge(ref[:500], ref[500:], coverage=0.9)
    assert 0 < info["val_frac_penalised"] < 0.25  # ~10% of held-out reference windows
    calm = torch.as_tensor(ref[500:510])
    rough = calm + 0.05 * torch.randn(calm.shape, generator=torch.Generator().manual_seed(0), dtype=calm.dtype)
    p_calm, p_rough = head.penalty(calm), head.penalty(rough)
    assert p_rough.min() > p_calm.max() and p_rough.min() > 0
    smoother = torch.as_tensor(np.repeat(ref[500:501].mean(1, keepdims=True), W, axis=1))  # constant velocity
    assert head.penalty(smoother).item() == 0.0  # never penalised for being smoother
    assert torch.allclose(head.penalty(3.0 * rough), p_rough, rtol=1e-3)  # same shape, faster: same penalty
    assert torch.allclose(head.log_prob(rough), -p_rough)


def test_hinge_prior_round_trips_and_works_in_the_loss(tmp_path):
    data = _windows_with_context(400)
    prior, info = fit_conditional(data, np.ones(len(data["win"]), bool), "stage", min_windows=100, head="hinge")
    assert prior.head_kind == "hinge" and set(prior.priors) == {"all", "s0", "s1"}
    prior.save(tmp_path / "h.npz")
    back = ConditionalMotionPrior.load(tmp_path / "h.npz")
    win = torch.as_tensor(data["win"][:20])
    st, co = data["stage"][:20], data["color"][:20]
    assert torch.allclose(prior.log_prob(win, st, co), back.log_prob(win, st, co))
    assert torch.allclose(back.log_prob(win, st, co, raw=True), back.log_prob(win, st, co))  # no Jacobian
    a_hat = (0.3 * torch.randn(1, 50, 7, generator=torch.Generator().manual_seed(3))).requires_grad_(True)
    n = 50 - W + 1
    aux, _ = prior_aux(back, a_hat, torch.tensor([0.0]), torch.zeros(1, n, dtype=torch.long), torch.tensor([0]),
                       torch.ones(1, n, dtype=torch.bool))
    aux.backward()
    assert aux.item() > 0 and torch.isfinite(a_hat.grad).all() and a_hat.grad.abs().sum() > 0


# ---------------------------------------------------------------- stage table

@needs_demos
def test_stage_table_matches_step_stages_and_clamps_at_episode_end():
    eps = load_demo_episodes(T3_DEMOS)
    table = StageTable(eps)
    ep = eps[3]
    st = step_stages(ep.actions)
    n = 50 - W + 1
    got = table.window_stages(torch.tensor([ep.first_index]), n)[0].numpy()
    assert np.array_equal(got, st[np.arange(n) + W // 2])
    last = ep.first_index + len(ep.actions) - 1
    tail = table.window_stages(torch.tensor([last]), n)[0]
    assert (tail == st[-1]).all()  # past the end -> last frame's stage
    with pytest.raises(KeyError):
        table.window_stages(torch.tensor([10 ** 7]), n)


@needs_demos
def test_demo_windows_have_stage_and_colour():
    data = demo_windows(load_demo_episodes(T3_DEMOS)[:10])
    assert set(np.unique(data["stage"])) == {0, 1, 2}
    assert set(np.unique(data["color"])) <= {0, 1}
    assert data["win"].shape[1:] == (W, 7)


# ---------------------------------------------------------------- prior loss

def test_colour_from_tokens():
    tok = torch.tensor([[1, RED_TOKEN, 2], [BLUE_TOKEN, 0, 0], [5, 6, 7], [RED_TOKEN, BLUE_TOKEN, 0]])
    assert colour_from_tokens(tok).tolist() == [0, 1, -1, -1]


def test_colour_from_tokens_green_and_word_list_agree():
    from final_study.ctx_prior import COLOR_WORDS, color_of
    from final_study.prior_loss import GREEN_TOKEN
    tok = torch.tensor([[GREEN_TOKEN, 0], [GREEN_TOKEN, RED_TOKEN]])
    assert colour_from_tokens(tok).tolist() == [2, -1]
    assert COLOR_WORDS.index("green") == 2
    t4 = "Place the {} cube in the left-hand box and the remaining cubes in the right-hand box."
    assert [color_of(t4.format(c)) for c in ("red", "blue", "green")] == [0, 1, 2]
    assert color_of("Toggle the blue switch on the table") == 1


def test_denoised_chunk_recovers_raw_actions_when_velocity_is_exact():
    g = torch.Generator().manual_seed(0)
    actions = torch.randn(3, 50, 32, generator=g)
    noise = torch.randn(3, 50, 32, generator=g)
    time = torch.rand(3, generator=g)
    mean, std = torch.arange(7.0), torch.full((7,), 2.0)
    a_hat = denoised_chunk(noise, time, noise - actions, actions, mean, std)
    assert torch.allclose(a_hat, actions[:, :, :7] * std + mean, atol=1e-5)


def _fitted_prior():
    data = _windows_with_context(400)
    return fit_conditional(data, np.ones(len(data["win"]), bool), "stage", min_windows=100, ks=(1,))[0]


def test_prior_aux_matches_manual_weighted_mean_and_masks_padding():
    prior = _fitted_prior()
    g = torch.Generator().manual_seed(1)
    a_hat = 0.05 * torch.randn(2, 50, 7, generator=g)
    time = torch.tensor([0.2, 0.7])
    n = 50 - W + 1
    stage = torch.zeros(2, n, dtype=torch.long)
    stage[:, 20:] = 1
    colour = torch.tensor([0, 1])
    pad = torch.zeros(2, 50, dtype=torch.bool)
    pad[1, 45:] = True
    valid = window_valid(pad, 2, n, "cpu")
    assert valid[0].all() and not valid[1, -1] and valid[1, 45 - W]
    aux, info = prior_aux(prior, a_hat, time, stage, colour, valid)
    wins = a_hat.unfold(1, W, 1).permute(0, 1, 3, 2)
    total, weight = 0.0, 0.0
    for b in range(2):
        for j in range(n):
            if valid[b, j]:
                lp = prior.log_prob(wins[b, j][None], [int(stage[b, j])], [int(colour[b])]).item()
                total += -(1 - time[b].item()) * lp
                weight += 1 - time[b].item()
    assert aux.item() == pytest.approx(total / weight, rel=1e-4)
    assert set(info) >= {"prior_nll_s0", "prior_nll_s1", "prior_valid_frac"}


def test_prior_aux_t_max_keeps_only_low_noise_samples():
    prior = _fitted_prior()
    g = torch.Generator().manual_seed(3)
    a_hat = (0.05 * torch.randn(2, 50, 7, generator=g)).requires_grad_(True)
    n = 50 - W + 1
    stage, colour = torch.zeros(2, n, dtype=torch.long), torch.tensor([0, 1])
    valid = torch.ones(2, n, dtype=torch.bool)
    both = torch.tensor([0.2, 0.8])
    low_only = prior_aux(prior, a_hat[:1], both[:1], stage[:1], colour[:1], valid[:1])[0]
    aux, info = prior_aux(prior, a_hat, both, stage, colour, valid, t_max=0.5)
    assert aux.item() == pytest.approx(low_only.item(), rel=1e-5)
    assert info["prior_active_frac"] == 0.5
    aux.backward()
    assert a_hat.grad[0].abs().sum() > 0 and a_hat.grad[1].abs().sum() == 0
    none, info = prior_aux(prior, a_hat, torch.tensor([0.6, 0.9]), stage, colour, valid, t_max=0.5)
    assert none.item() == 0.0 and info["prior_active_frac"] == 0.0
    none.backward()  # still part of the graph: no error when the whole batch is masked
    assert {"prior_nll_s0"} <= set(info)  # logging uses every sample regardless of t_max


def test_prior_aux_gradient_moves_actions_toward_the_prior():
    prior = _fitted_prior()
    g = torch.Generator().manual_seed(2)
    a_hat = (0.3 * torch.randn(1, 50, 7, generator=g)).requires_grad_(True)  # rough, unlike stage 0 demos
    n = 50 - W + 1
    args = (torch.tensor([0.0]), torch.zeros(1, n, dtype=torch.long), torch.tensor([0]),
            torch.ones(1, n, dtype=torch.bool))
    opt = torch.optim.Adam([a_hat], lr=1e-3)  # raw NLL of far-off windows is ~1e5: plain SGD overshoots
    before = prior_aux(prior, a_hat, *args)[0].item()
    for _ in range(20):
        opt.zero_grad()
        prior_aux(prior, a_hat, *args)[0].backward()
        opt.step()
    assert prior_aux(prior, a_hat, *args)[0].item() < before


# ---------------------------------------------------------------- hinge_spec (Jaemin's frequency features)

def _smooth_windows_of(n, win_len, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, win_len)[None, :, None]
    return 0.2 * np.sin(np.pi * t + rng.uniform(0, 1, (n, 1, 7))) + 0.001 * rng.normal(size=(n, win_len, 7))


def test_spectral_features_are_scale_free_and_rise_with_high_frequency():
    from final_study.ctx_prior import SPEC_W, spectral_features

    win = torch.as_tensor(_smooth_windows_of(50, SPEC_W))
    f = spectral_features(win)
    assert f.shape == (50, 5) and torch.isfinite(f).all()
    assert torch.allclose(spectral_features(3.0 * win), f, atol=5e-3)  # faster, same shape: same features
    ripple = 0.02 * torch.sin(2 * np.pi * 7.0 * torch.arange(SPEC_W, dtype=win.dtype) / 20.0)[None, :, None]
    g = spectral_features(win + ripple)  # 7 Hz at 20 Hz control: inside the 5-10 Hz band
    assert (g[:, 4] > f[:, 4] + 1).all()


def test_spectral_hinge_penalises_rough_never_smoother_and_ignores_speed():
    from final_study.ctx_prior import SPEC_W, SpectralHingeHead, fit_hinge

    ref = _smooth_windows_of(600, SPEC_W)
    head, info = fit_hinge(ref[:500], ref[500:], coverage=0.9, kind="hinge_spec")
    assert isinstance(head, SpectralHingeHead) and head.win_len == SPEC_W
    assert 0 < info["val_frac_penalised"] < 0.25
    calm = torch.as_tensor(ref[500:510])
    rough = calm + 0.05 * torch.randn(calm.shape, generator=torch.Generator().manual_seed(0), dtype=calm.dtype)
    assert head.penalty(rough).min() > head.penalty(calm).max() and head.penalty(rough).min() > 0
    constant = torch.as_tensor(np.repeat(ref[500:501].mean(1, keepdims=True), SPEC_W, axis=1))
    assert head.penalty(constant).item() == 0.0  # constant velocity: never penalised
    assert torch.allclose(head.penalty(3.0 * rough), head.penalty(rough), rtol=1e-2)
    with pytest.raises(ValueError):
        fit_hinge(ref[:, :W], ref[:, :W], kind="hinge_spec")  # wrong window length


def test_hinge_spec_prior_round_trips_and_scores_its_own_windows_in_the_loss(tmp_path):
    from final_study.ctx_prior import SPEC_W

    rng = np.random.default_rng(0)
    win = np.concatenate([_smooth_windows_of(300, SPEC_W, seed=1), 0.02 * rng.normal(size=(300, SPEC_W, 7))])
    data = {"win": win, "stage": np.repeat([0, 1], 300), "color": rng.integers(0, 2, 600),
            "episode": np.arange(600) // 10}
    prior, _ = fit_conditional(data, np.ones(600, bool), "stage", min_windows=100, head="hinge_spec")
    assert prior.head_kind == "hinge_spec" and prior.win_len == SPEC_W
    prior.save(tmp_path / "s.npz")
    back = ConditionalMotionPrior.load(tmp_path / "s.npz")
    assert back.win_len == SPEC_W and back.meta["W"] == SPEC_W
    w = torch.as_tensor(win[:20])
    assert torch.allclose(prior.log_prob(w, data["stage"][:20], data["color"][:20]),
                          back.log_prob(w, data["stage"][:20], data["color"][:20]))
    a_hat = (0.3 * torch.randn(2, 50, 7, generator=torch.Generator().manual_seed(3))).requires_grad_(True)
    n = 50 - SPEC_W + 1
    pad = torch.zeros(2, 50, dtype=torch.bool)
    pad[1, 45:] = True
    valid = window_valid(pad, 2, n, "cpu", SPEC_W)
    assert valid.shape == (2, n) and valid[0].all() and valid[1].sum() == 45 - SPEC_W + 1
    aux, _ = prior_aux(back, a_hat, torch.tensor([0.0, 0.2]), torch.zeros(2, n, dtype=torch.long),
                       torch.tensor([0, 1]), valid)
    aux.backward()
    assert aux.item() > 0 and torch.isfinite(a_hat.grad).all() and a_hat.grad.abs().sum() > 0
    with pytest.raises(ValueError):  # windows of the GMM length do not fit this prior
        prior_aux(back, a_hat.detach(), torch.tensor([0.0, 0.2]), torch.zeros(2, 50 - W + 1, dtype=torch.long),
                  torch.tensor([0, 1]), torch.ones(2, 50 - W + 1, dtype=torch.bool))


def test_prior_with_mixed_window_lengths_is_refused():
    from final_study.ctx_prior import SPEC_W, HingeHead, SpectralHingeHead

    with pytest.raises(ValueError):
        ConditionalMotionPrior("stage", {"all": HingeHead(np.zeros(14), np.ones(14)),
                                         "s0": SpectralHingeHead(np.zeros(5), np.ones(5))})
    assert ConditionalMotionPrior("none", {"all": SpectralHingeHead(np.zeros(5), np.ones(5))}).win_len == SPEC_W


def test_stage_table_and_demo_windows_use_the_window_centre_of_any_length():
    from final_study.ctx_prior import SPEC_W, DemoEpisode

    acts = _toy_episode(n_approach=30, n_pause=5, n_push=25, n_idle=20)
    eps = [DemoEpisode(0, 0, "toggle the red switch", acts), DemoEpisode(1, len(acts), "toggle the blue switch", acts)]
    st = step_stages(acts)
    table = StageTable(eps)
    for L in (W, SPEC_W):
        n = 50 - L + 1
        got = table.window_stages(torch.tensor([len(acts) + 2]), n, L)[0].numpy()
        assert np.array_equal(got, st[np.minimum(2 + np.arange(n) + L // 2, len(acts) - 1)])
        data = demo_windows(eps, win_len=L)
        k = len(acts) - L + 1
        assert data["win"].shape == (2 * k, L, 7)
        assert np.array_equal(data["stage"][:k], st[np.arange(k) + L // 2])
        assert np.array_equal(data["win"][k + 3], acts[3:3 + L, :7])
