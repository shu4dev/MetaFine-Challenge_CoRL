"""final_study.blending with lerobot's real ``PI0Policy.select_action`` queue logic on a stub policy.

    pytest final_study/tests/test_blending.py
"""

from __future__ import annotations

import sys
import types
from collections import deque
from pathlib import Path

import pytest
import torch

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

from final_study.blending import blend_chunks, enable_blending  # noqa: E402

H, D, N = 50, 8, 25


class StubPolicy:
    """Chunk c is constant c in the arm dims and (-1)^c in the gripper dim."""

    def __init__(self):
        from lerobot.policies.pi0.modeling_pi0 import PI0Policy

        self._select = PI0Policy.select_action
        self.config = types.SimpleNamespace(n_action_steps=N)
        self.calls = 0
        self.reset()

    def reset(self):
        self._action_queue = deque(maxlen=self.config.n_action_steps)

    def _rtc_enabled(self):
        return False

    def eval(self):
        return self

    def predict_action_chunk(self, batch, **kw):
        c = self.calls
        self.calls += 1
        chunk = torch.full((1, H, D), float(c))
        chunk[:, :, 7] = (-1.0) ** c
        return chunk

    def select_action(self, batch):
        return self._select(self, batch)


def _run(policy, steps):
    return torch.stack([policy.select_action({})[0] for _ in range(steps)])


def test_without_blending_the_switch_is_a_step():
    a = _run(StubPolicy(), 2 * N)
    assert torch.all(a[:N, :7] == 0) and torch.all(a[N:, :7] == 1)


def test_blending_ramps_from_the_old_chunk_to_the_new_one():
    k = 4
    p = StubPolicy()
    enable_blending(p, k)
    a = _run(p, 3 * N)
    assert torch.all(a[:N, :7] == 0)  # first chunk: nothing to blend with
    ramp = a[N:N + k, 0]
    assert torch.allclose(ramp, torch.arange(1, k + 1) / (k + 1))  # old value 0 -> new value 1
    assert torch.all(a[N + k:2 * N, :7] == 1)
    # the third chunk blends with the second chunk's continuation (value 1), not with the first chunk
    assert torch.allclose(a[2 * N:2 * N + k, 0], 1 + torch.arange(1, k + 1) / (k + 1))
    assert torch.all(a[N:2 * N, 7] == -1) and torch.all(a[2 * N:, 7] == 1)  # gripper never blended


def test_reset_forgets_the_previous_chunk():
    p = StubPolicy()
    enable_blending(p, 4)
    _run(p, N)
    p.reset()
    a = _run(p, N)
    assert torch.all(a[:, :7] == 1)  # new episode: first chunk is not blended


def test_blend_chunks_edge_cases():
    new = torch.ones(1, H, D)
    assert blend_chunks(None, new, N, 5) is new
    assert blend_chunks(torch.zeros(1, H, D), new, N, 0) is new
    short = torch.zeros(1, N + 2, D)  # previous chunk has only 2 actions past the switch
    out = blend_chunks(short, new, N, 5)
    assert torch.allclose(out[0, :2, 0], torch.tensor([1 / 6, 2 / 6])) and torch.all(out[0, 2:, 0] == 1)


def test_run_eval_exposes_the_flag():
    src = (_REPO / "tools" / "run_eval.py").read_text()
    assert "--blend" in src and "enable_blending(policy, args.blend)" in src


@pytest.mark.parametrize("k", [1, 5, 10])
def test_blended_switch_is_smoother_than_a_step(k):
    p = StubPolicy()
    enable_blending(p, k)
    a = _run(p, 2 * N)[:, 0]
    jump = (a[1:] - a[:-1]).abs().max().item()
    assert jump == pytest.approx(1 / (k + 1))


# --------------------------------------------------------------------------- #
# Motion gate (BLEND_GATE_EPS)                                                 #
# --------------------------------------------------------------------------- #

from final_study.blending import GATE_LOOKAHEAD, MotionGate  # noqa: E402

MEAN = torch.tensor([0.01] * 7 + [-0.2])
STD = torch.tensor([0.1] * 7 + [1.0])


def _norm(raw: torch.Tensor) -> torch.Tensor:
    return (raw - MEAN) / STD


def _chunk(arm: float, grip: float = -1.0) -> torch.Tensor:
    raw = torch.full((1, H, D), arm)
    raw[..., 7] = grip
    return _norm(raw)


def _gate() -> MotionGate:
    return MotionGate(MEAN, STD, eps=0.01)


def test_gate_blends_when_both_chunks_move():
    k, g = 5, _gate()
    prev, new = _chunk(0.05), _chunk(0.10)
    gated, plain = blend_chunks(prev, new, N, k, g), blend_chunks(prev, new, N, k)
    assert torch.allclose(gated, plain) and not torch.allclose(gated, new)
    assert g.counts == {"switches": 1, "blended": 1, "skipped_still": 0, "skipped_gripper": 0}


@pytest.mark.parametrize("where", ["prev", "new", "new_lookahead"])
def test_gate_skips_when_a_still_step_is_near_the_switch(where):
    k, g = 5, _gate()
    prev, new = _chunk(0.05), _chunk(0.10)
    if where == "prev":  # the old chunk was about to stop (e.g. the look pause)
        prev[0, N + 2, :7] = _norm(torch.zeros(1, 1, D))[0, 0, :7]
    elif where == "new":  # the new chunk starts from rest (leaving the pause)
        new[0, 0, :7] = _norm(torch.zeros(1, 1, D))[0, 0, :7]
    else:  # a stop just after the blended steps (the press)
        new[0, k + GATE_LOOKAHEAD - 1, :7] = _norm(torch.zeros(1, 1, D))[0, 0, :7]
    out = blend_chunks(prev, new, N, k, g)
    assert torch.equal(out, new)
    assert g.counts["skipped_still"] == 1 and g.counts["blended"] == 0


def test_gate_ignores_a_stop_past_the_lookahead():
    k, g = 5, _gate()
    prev, new = _chunk(0.05), _chunk(0.10)
    new[0, k + GATE_LOOKAHEAD, :7] = _norm(torch.zeros(1, 1, D))[0, 0, :7]
    assert not torch.equal(blend_chunks(prev, new, N, k, g), new) and g.counts["blended"] == 1


def test_gate_skips_a_gripper_change():
    g = _gate()
    prev, new = _chunk(0.05, grip=1.0), _chunk(0.10, grip=-1.0)
    assert torch.equal(blend_chunks(prev, new, N, 5, g), new)
    assert g.counts["skipped_gripper"] == 1 and g.counts["skipped_still"] == 0


def test_gate_uses_raw_actions_not_normalised_ones():
    # raw 0.005 (still) normalises to -0.05: large in normalised units, still in raw ones
    g = _gate()
    prev, new = _chunk(0.05), _chunk(0.005)
    assert torch.equal(blend_chunks(prev, new, N, 5, g), new)


def test_gate_is_per_batch_row():
    g = _gate()
    prev = torch.cat([_chunk(0.05), _chunk(0.05)])
    new = torch.cat([_chunk(0.10), _chunk(0.0)])
    out = blend_chunks(prev, new, N, 5, g)
    assert not torch.equal(out[0], new[0]) and torch.equal(out[1], new[1])
    assert g.counts["switches"] == 2 and g.counts["blended"] == 1


def test_gate_handles_padded_action_dims():
    g = _gate()
    pad = lambda c: torch.cat([c, torch.zeros(1, H, 24)], dim=-1)  # noqa: E731
    out = blend_chunks(pad(_chunk(0.05)), pad(_chunk(0.10)), N, 5, g)
    assert g.counts["blended"] == 1 and out.shape[-1] == 32


def test_gate_from_env_reads_stats_and_writes_the_log(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    import final_study.blending as B

    save_file({"action.mean": MEAN, "action.std": STD}, str(tmp_path / B.STATS_FILE))
    monkeypatch.setenv("BLEND_GATE_EPS", "0.01")
    monkeypatch.setenv("BLEND_STATS", str(tmp_path))
    monkeypatch.delenv("BLEND_LOG", raising=False)
    g = B.gate_from_env()
    assert isinstance(g, MotionGate) and g.eps == 0.01 and torch.allclose(g.std, STD)
    monkeypatch.delenv("BLEND_GATE_EPS")
    assert B.gate_from_env() is None
    monkeypatch.setenv("BLEND_GATE_EPS", "0.01")
    monkeypatch.delenv("BLEND_STATS")
    with pytest.raises(SystemExit):
        B.gate_from_env()


def test_gated_policy_end_to_end(tmp_path, monkeypatch):
    """Stub policy whose chunks move (raw 0.05 per step), except chunk 2, which starts from rest."""
    from safetensors.torch import save_file

    import final_study.blending as B

    save_file({"action.mean": MEAN, "action.std": STD}, str(tmp_path / B.STATS_FILE))
    monkeypatch.setenv("BLEND_GATE_EPS", "0.01")
    monkeypatch.setenv("BLEND_STATS", str(tmp_path))
    log = tmp_path / "log.json"
    monkeypatch.setenv("BLEND_LOG", str(log))

    class Moving(StubPolicy):
        def predict_action_chunk(self, batch, **kw):
            c = self.calls
            self.calls += 1
            chunk = _chunk(0.05 * (c + 1))
            if c == 2:
                chunk[0, :3, :7] = _norm(torch.zeros(1, 1, D))[0, 0, :7]
            return chunk

    p = Moving()
    enable_blending(p, 5)
    a = _run(p, 3 * N)
    assert not torch.allclose(a[N:N + 5, 0], _chunk(0.10)[0, :5, 0])  # switch 1: blended
    assert torch.allclose(a[2 * N:2 * N + 5, 0], _chunk(0.15)[0, :5, 0].clone().index_put_(
        (torch.arange(3),), _norm(torch.zeros(1, 1, D))[0, 0, 0].expand(3)))  # switch 2: starts at rest, unchanged
    assert p._blend_gate.counts["blended"] == 1 and p._blend_gate.counts["skipped_still"] == 1
