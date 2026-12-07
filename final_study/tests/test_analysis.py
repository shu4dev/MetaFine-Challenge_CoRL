"""final_study.analysis / compare.py on synthetic run folders with known answers.

    pytest final_study/tests/test_analysis.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

from final_study.analysis import (abstract_target, episode_metrics, find_runs, load_run, markdown, outcome,  # noqa: E402
                                  run_comparison)

DT = 0.05
N_APPROACH, N_PRESS = 40, 40


def _min_jerk(p0, p1, n):
    s = np.linspace(0, 1, n)[:, None]
    return p0 + (p1 - p0) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)


def _episode(jerky: bool, rng):
    p0, p1, p2 = np.array([0.3, 0.0, 0.4]), np.array([0.5, 0.1, 0.15]), np.array([0.5, 0.1, 0.10])
    pos = np.concatenate([_min_jerk(p0, p1, N_APPROACH), _min_jerk(p1, p2, N_PRESS)])
    if jerky:
        pos[:N_APPROACH] += 0.002 * np.sign(np.sin(np.arange(N_APPROACH) * 1.7))[:, None] * rng.uniform(0.5, 1, (N_APPROACH, 3))
    act = np.zeros((len(pos), 8))
    act[:-1, :3] = np.diff(pos, axis=0) * 10
    act[:, 7] = 1.0
    act[N_APPROACH:, 7] = -1.0
    tcp = np.concatenate([pos, np.tile([1, 0, 0, 0], (len(pos), 1))], axis=1)
    return act.astype(np.float32), tcp.astype(np.float32)


def make_run(root: Path, name: str, scenes, success, jerky: bool, torch_seed: int = 0, seed: int = 0) -> Path:
    """``success(scene, variant) -> 'right' | 'wrong' | 'both' | 'none'``."""
    rng = np.random.default_rng(seed)
    run = root / name
    (run / "episodes").mkdir(parents=True)
    rows = []
    for s in scenes:
        for v in ("red", "blue"):
            o = success(s, v)
            target, other = o in ("right", "both"), o in ("wrong", "both")
            red, blue = (target, other) if v == "red" else (other, target)
            act, tcp = _episode(jerky, rng)
            eid = f"und-clean-s{s:06d}-{v}"
            np.savez(run / "episodes" / f"{eid}.npz", action=act, qpos=np.zeros((len(act), 9), np.float32),
                     tcp_pose=tcp, success=target, seed=s, instruction=v, dt=np.float32(DT))
            rows.append({"episode_id": eid, "protocol": "understanding", "condition": "clean", "seed": s,
                         "variant": v, "instruction": f"Toggle the {v} switch on the table", "success": target,
                         "episode_length": len(act), "completion_time_s": len(act) * DT,
                         "traj_file": f"episodes/{eid}.npz", "red_toggled": red, "blue_toggled": blue})
    pd.DataFrame(rows).to_csv(run / "episodes.csv", index=False)
    (run / "run.json").write_text(json.dumps({"eval_passthrough_args": ["--torch-seed", str(torch_seed)]}))
    return run


SCENES = list(range(100, 160))


REF_CYCLE = ("right",) * 5 + ("both",) * 2 + ("wrong",) * 2 + ("none",)


def ref_outcome(s, v):  # 50% right, 20% both, 20% wrong, 10% none
    return REF_CYCLE[(s + (v == "red")) % 10]


def better_outcome(s, v):  # every ref "wrong"/"none" becomes "right"
    o = ref_outcome(s, v)
    return "right" if o in ("wrong", "none") else o


def test_outcome_truth_table():
    assert outcome("red", True, False) == "right"
    assert outcome("red", False, True) == "wrong"
    assert outcome("blue", True, True) == "both"
    assert outcome("blue", False, False) == "none"
    assert outcome("blue", False, True) == "right"


def test_episode_metrics_split_at_gripper_close(tmp_path):
    run = make_run(tmp_path, "r", [1], lambda s, v: "right", jerky=False)
    smooth = episode_metrics(run / "episodes" / "und-clean-s000001-red.npz")
    run2 = make_run(tmp_path, "j", [1], lambda s, v: "right", jerky=True)
    jerky = episode_metrics(run2 / "episodes" / "und-clean-s000001-red.npz")
    assert smooth["time_approach_s"] == pytest.approx(N_APPROACH * DT)
    assert smooth["ldlj_approach"] > jerky["ldlj_approach"] + 1.0  # closer to 0 = smoother
    assert smooth["ldlj_press"] == pytest.approx(jerky["ldlj_press"])  # jitter only in the approach
    assert smooth["closed_gripper"]


def test_find_runs_recurses_and_globs(tmp_path):
    make_run(tmp_path / "rq2" / "control_s1000", "2026-12-01_000000", [1], ref_outcome, jerky=True)
    make_run(tmp_path / "rq2" / "control_s1001", "2026-12-01_000001", [1], ref_outcome, jerky=True)
    make_run(tmp_path / "rq2" / "smooth_s1000", "2026-12-01_000002", [1], ref_outcome, jerky=False)
    assert len(find_runs([str(tmp_path / "rq2" / "control_s*")])) == 2
    assert len(find_runs([str(tmp_path / "rq2" / "*")])) == 3


def test_load_run_reads_outcomes_and_torch_seed(tmp_path):
    run = make_run(tmp_path, "r", SCENES[:10], ref_outcome, jerky=False, torch_seed=3)
    e = load_run(run)
    assert len(e) == 20 and set(e["torch_seed"]) == {"3"}
    assert e["success"].mean() == pytest.approx(0.7)  # right + both
    assert (e["outcome"] == "right").mean() == pytest.approx(0.5)


def test_better_and_smoother_model_meets_the_abstract_target(tmp_path):
    ref = make_run(tmp_path, "ref", SCENES, ref_outcome, jerky=True)
    new = make_run(tmp_path, "new", SCENES, better_outcome, jerky=False)
    res = {r.name: r for r in run_comparison({"ref": [ref], "new": [new]}, "ref", b=2000)}
    v = res["new"].vs_ref
    assert v["success"]["diff"] == pytest.approx(0.3) and v["success"]["lo"] > 0.15
    assert v["success"]["p"] < 0.001 and v["success"]["gained"] == 36 and v["success"]["lost"] == 0
    assert v["right"]["diff"] == pytest.approx(0.3)
    assert v["ldlj_approach"]["model_median"] > v["ldlj_approach"]["ref_median"]
    assert v["ldlj_approach"]["p"] < 0.001
    assert v["target"]["approach_dj_reduction"] > 0.2 and v["target"]["verdict"] == "met"
    md = markdown(list(res.values()), "ref")
    assert "| new |" in md and "met" in md


def test_time_tolerance_only_relaxes_the_time_rule():
    res = {"success": {"lo": -0.01, "hi": 0.1}, "ldlj_approach": {"model_median": -6.6, "ref_median": -7.0},
           "completion_time_s": {"model_median": 4.45, "ref_median": 4.40}}
    strict = abstract_target(res, 0.05, 0.20)
    tol = abstract_target(res, 0.05, 0.20, time_tol=0.05)
    assert strict["verdict"] == "not met" and not strict["time_not_increased"]
    assert tol["verdict"] == "met" and tol["time_not_increased"]
    res["completion_time_s"]["model_median"] = 4.70  # +6.8%: beyond 5%
    assert abstract_target(res, 0.05, 0.20, time_tol=0.05)["verdict"] == "not met"


def test_identical_models_show_no_difference(tmp_path):
    a = make_run(tmp_path, "a", SCENES, ref_outcome, jerky=True, seed=0)
    b = make_run(tmp_path, "b", SCENES, ref_outcome, jerky=True, seed=0)
    v = {r.name: r for r in run_comparison({"a": [a], "b": [b]}, "a", b=1000)}["b"].vs_ref
    assert v["success"]["diff"] == 0 and v["success"]["p"] > 0.9
    assert v["target"]["verdict"] == "not met"  # no jerk reduction


def test_multi_run_model_pools_runs_and_drops_mcnemar(tmp_path):
    ref = make_run(tmp_path, "ref", SCENES, ref_outcome, jerky=True)
    r1 = make_run(tmp_path, "new_t0", SCENES, better_outcome, jerky=False, torch_seed=0)
    r2 = make_run(tmp_path, "new_t1", SCENES, ref_outcome, jerky=False, torch_seed=1)
    res = {r.name: r for r in run_comparison({"ref": [ref], "new": [r1, r2]}, "ref", b=1000)}
    s = res["new"].summary
    assert s["n_runs"] == 2 and s["n_episodes"] == 240
    v = res["new"].vs_ref["success"]
    assert v["diff"] == pytest.approx(0.15) and "gained" not in v


def test_compare_cli_end_to_end(tmp_path):
    make_run(tmp_path / "runs" / "control_s1000", "t0", SCENES[:20], ref_outcome, jerky=True)
    make_run(tmp_path / "runs" / "smooth_s1000", "t0", SCENES[:20], better_outcome, jerky=False)
    out = tmp_path / "report"
    cmd = [sys.executable, str(_REPO / "final_study" / "compare.py"), "--ref", "control",
           "--model", f"control={tmp_path}/runs/control_s*", "--model", f"smooth={tmp_path}/runs/smooth_s*",
           "--out", str(out), "--bootstrap", "500"]
    done = subprocess.run(cmd, capture_output=True, text=True, cwd=_REPO)
    assert done.returncode == 0, done.stderr
    assert (out / "summary.md").exists() and (out / "summary.json").exists()
    assert len(pd.read_csv(out / "episodes.csv")) == 80


# --------------------------------------------------------------------------- #
# T4 (put_blocks_into_boxes): cube in the left box, stage progress, 3 pick-and-place cycles
# --------------------------------------------------------------------------- #

from final_study.analysis import outcome_t4  # noqa: E402
from final_study.stages import gripper_segments, step_stages  # noqa: E402

N_SEG = 30


def _t4_episode(jerky: bool, rng):
    """3 x (approach open, transport closed) + a short retreat; jitter on every moving segment."""
    pts = [np.array(p) for p in ([0.3, 0.0, 0.4], [0.5, 0.1, 0.1], [0.4, -0.2, 0.2], [0.5, 0.0, 0.1],
                                 [0.4, 0.2, 0.2], [0.5, -0.1, 0.1], [0.4, 0.2, 0.2], [0.4, 0.2, 0.3])]
    segs = [_min_jerk(p0, p1, N_SEG) for p0, p1 in zip(pts[:-1], pts[1:])]
    if jerky:
        segs = [s + 0.002 * np.sign(np.sin(np.arange(N_SEG) * 1.7))[:, None] * rng.uniform(0.5, 1, (N_SEG, 3))
                for s in segs]
    pos = np.concatenate(segs)
    act = np.zeros((len(pos), 8))
    act[:-1, :3] = np.diff(pos, axis=0) * 10
    grip = np.concatenate([np.full(N_SEG, 1.0 if i % 2 == 0 else -1.0) for i in range(len(segs))])
    act[:, 7] = grip
    tcp = np.concatenate([pos, np.tile([1, 0, 0, 0], (len(pos), 1))], axis=1)
    return act.astype(np.float32), tcp.astype(np.float32)


def make_t4_run(root: Path, name: str, scenes, result, jerky: bool, seed: int = 0) -> Path:
    """``result(scene, variant) -> (cube_in_left, stage_id)``."""
    rng = np.random.default_rng(seed)
    run = root / name
    (run / "episodes").mkdir(parents=True)
    rows = []
    for s in scenes:
        for v in ("red", "blue", "green"):
            left, stage = result(s, v)
            act, tcp = _t4_episode(jerky, rng)
            eid = f"und-clean-s{s:06d}-{v}"
            np.savez(run / "episodes" / f"{eid}.npz", action=act, qpos=np.zeros((len(act), 9), np.float32),
                     tcp_pose=tcp, success=stage == 3, seed=s, instruction=v, dt=np.float32(DT))
            rows.append({"episode_id": eid, "protocol": "understanding", "condition": "clean", "seed": s,
                         "variant": v, "instruction": f"Place the {v} cube in the left-hand box",
                         "success": stage == 3, "episode_length": len(act), "completion_time_s": len(act) * DT,
                         "traj_file": f"episodes/{eid}.npz", "instructed": v, "cube_in_left": left,
                         "stage_id": stage})
    pd.DataFrame(rows).to_csv(run / "episodes.csv", index=False)
    (run / "run.json").write_text(json.dumps({"eval_passthrough_args": ["--torch-seed", "0"]}))
    return run


def t4_ref(s, v):  # 1/3 full success, 1/3 first cube only, 1/3 wrong cube in the left box
    k = (s + ("red", "blue", "green").index(v)) % 3
    return [(v, 3), (v, 1), ("green" if v != "green" else "red", 0)][k]


def test_outcome_t4_truth_table():
    assert outcome_t4("red", "red") == "right"
    assert outcome_t4("red", "blue") == "wrong"
    assert outcome_t4("green", "multi:red,green") == "wrong"
    assert outcome_t4("blue", "none") == "none"
    assert outcome_t4("blue", float("nan")) == "none"


def test_stages_and_segments_on_a_t4_episode():
    act, _ = _t4_episode(False, np.random.default_rng(0))
    segs = gripper_segments(act)
    assert [k for k, _, _ in segs] == ["open", "closed"] * 3 + ["open"]
    st = step_stages(act)
    assert (st[:N_SEG] == 0).all() and (st[N_SEG:2 * N_SEG] == 1).all() and (st[2 * N_SEG:3 * N_SEG] == 0).all()


def test_t4_episode_metrics_cover_every_cycle(tmp_path):
    smooth = make_t4_run(tmp_path, "s", [1], lambda s, v: ("red", 3), jerky=False)
    jerky = make_t4_run(tmp_path, "j", [1], lambda s, v: ("red", 3), jerky=True)
    ms = episode_metrics(smooth / "episodes" / "und-clean-s000001-red.npz")
    mj = episode_metrics(jerky / "episodes" / "und-clean-s000001-red.npz")
    assert ms["n_closes"] == 3
    for col in ("ldlj_approach", "ldlj_approach_all", "ldlj_transport", "ldlj_transport1"):
        assert ms[col] > mj[col] + 1.0, col


def test_t4_load_run_and_comparison(tmp_path):
    ref = make_t4_run(tmp_path, "ref", SCENES[:30], t4_ref, jerky=True)
    new = make_t4_run(tmp_path, "new", SCENES[:30], t4_ref, jerky=False)
    e = load_run(ref)
    assert set(e["outcome"]) == {"right", "wrong"}
    assert e["progress"].mean() == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert e["first_done"].mean() == pytest.approx(2 / 3) and e["success"].mean() == pytest.approx(1 / 3)
    res = {r.name: r for r in run_comparison({"ref": [ref], "new": [new]}, "ref", b=500,
                                             jerk_cols=("ldlj_approach_all", "ldlj_transport"))}
    v = res["new"].vs_ref
    assert v["progress"]["diff"] == pytest.approx(0) and v["success"]["diff"] == pytest.approx(0)
    # first-cycle motion is paired on units that placed the first cube, the rest on full successes
    assert v["ldlj_approach"]["n_units"] == 60 and v["ldlj_transport"]["n_units"] == 30
    assert set(v["target"]["dj_reduction"]) == {"ldlj_approach_all", "ldlj_transport"}
    assert all(x > 0.2 for x in v["target"]["dj_reduction"].values())
    assert v["target"]["verdict"] == "met"
    md = markdown(list(res.values()), "ref")
    assert "stage progress" in md and "approach_all" in md
