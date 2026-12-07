"""final_study/mix_gate.py: the T3 mix rules on synthetic compare.py summaries.

    pytest final_study/tests/test_mix_gate.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def _report(d: Path, ref: str, *, diff=0.0, lo=-0.04, jerk=0.5, t_model=4.4, t_ref=4.4, ldlj_diff=0.5, p=1e-4):
    d.mkdir()
    vs = {"success": {"diff": diff, "lo": lo, "hi": diff + 0.04},
          "target": {"approach_dj_reduction": jerk},
          "completion_time_s": {"model_median": t_model, "ref_median": t_ref},
          "ldlj_approach": {"median_diff": ldlj_diff, "p": p, "n_units": 80}}
    (d / "summary.json").write_text(json.dumps({"reference": ref, "models": {"mix": {"vs_ref": vs}}}))
    return d


def _gate(split, c, h):
    r = subprocess.run([sys.executable, str(_REPO / "final_study/mix_gate.py"), split, str(c), str(h)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads((c / f"gate_{split}.json").read_text()), r.stdout


def test_dev_pass_and_each_failure(tmp_path):
    h = _report(tmp_path / "h", "hinge_l0.2")
    g, out = _gate("dev", _report(tmp_path / "ok", "control"), h)
    assert g["passed"] and "screen passed" in out
    for i, kw in enumerate([dict(jerk=0.39), dict(diff=-0.025), dict(t_model=4.63, t_ref=4.4)]):
        g, _ = _gate("dev", _report(tmp_path / f"bad{i}", "control", **kw), h)
        assert not g["passed"], kw
    g, _ = _gate("dev", _report(tmp_path / "c2", "control"), _report(tmp_path / "h2", "hinge_l0.2", p=0.06))
    assert not g["passed"]
    g, _ = _gate("dev", _report(tmp_path / "c3", "control"), _report(tmp_path / "h3", "hinge_l0.2", ldlj_diff=-0.1))
    assert not g["passed"]


def test_test_rules_use_the_ci(tmp_path):
    h = _report(tmp_path / "h", "hinge_l0.2")
    g, out = _gate("test", _report(tmp_path / "ok", "control", diff=0.0, lo=-0.04, jerk=0.21), h)
    assert g["passed"] and "replaces the hinge" in out
    g, _ = _gate("test", _report(tmp_path / "lo", "control", diff=0.01, lo=-0.051), h)
    assert not g["passed"]
    g, _ = _gate("test", _report(tmp_path / "c2", "control"), _report(tmp_path / "h2", "hinge_l0.2", lo=-0.06))
    assert not g["passed"]


def test_refuses_a_wrong_reference(tmp_path):
    c = _report(tmp_path / "c", "hinge_l0.2")
    r = subprocess.run([sys.executable, str(_REPO / "final_study/mix_gate.py"), "dev", str(c), str(c)],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "expected 'control'" in r.stderr
