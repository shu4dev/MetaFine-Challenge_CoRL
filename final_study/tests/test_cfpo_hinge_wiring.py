"""final_study/train_cfpo_hinge.py: the forward chain mark_bc -> CFPO -> hinge_bc -> lerobot. Runs the import in a
subprocess (it patches lerobot's pi0 module globally) with stubbed inner forwards, so no model is built. The real
run is checked by a SMOKE training on the GPU machine.

    pytest final_study/tests/test_cfpo_hinge_wiring.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
T3_DEMOS = _REPO / "demos/CoRL/toggle_switch_table/mixed/lerobot"
PRIOR = _REPO / "final_study/priors/t3_smooth_hinge_stage.npz"
pytestmark = pytest.mark.skipif(not (T3_DEMOS / "data").exists() or not PRIOR.exists(),
                                reason="needs the T3 demos and the T3 hinge prior")

SCRIPT = textwrap.dedent("""
    import sys
    sys.argv = ["train_cfpo_hinge.py", "--dataset.root=" + sys.argv[1], "--seed=1000"]
    import final_study.train_cfpo_hinge as X
    from lerobot.policies.pi0 import modeling_pi0 as M

    assert M.PI0Policy.forward is X.mark_bc
    assert X.C._forward is X.hinge_bc and X.H._forward is not X.hinge_bc
    calls = []
    X.H.forward = lambda self, b, r="mean": (calls.append(("hinge", b["tag"])), ("hinge_loss", {}))[1]
    X.H._forward = lambda self, b, r="mean": (calls.append(("plain", b["tag"])), ("plain_loss", {}))[1]

    def cfpo(self, batch, reduction="mean"):  # what look/pref_loss.forward does in T3's D stage: aim pass, then BC
        X.C._forward(self, {"tag": "aim"})
        return X.C._forward(self, batch, reduction)

    X.C.forward = cfpo
    loss, _ = M.PI0Policy.forward(None, {"tag": "bc"})
    assert loss == "hinge_loss", loss
    assert calls == [("plain", "aim"), ("hinge", "bc")], calls
    assert X._bc["batch"] is None
    print("WIRING OK")
""")


def _env(tmp_path, **extra):
    pairs = tmp_path / "pairs.json"
    pairs.write_text(json.dumps({"train": [], "branch_train": [[0, 1, 0, "red"]], "branch_held": [[0, 1, 0, "red"]]}))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(PYTHONPATH=str(_REPO), PYTHONNOUSERSITE="1", OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="",
               T3_PREF=str(pairs), PREF_BRANCH="1", PREF_SUM="1", PREF_DOSE="1", PREF_DOSE_BC="1",
               PRIOR_PATH=str(PRIOR), PRIOR_DATASET_ROOT=str(T3_DEMOS), PRIOR_LAMBDA="0.2")
    env.update(extra)
    return env


def test_hinge_scores_only_the_bc_batch(tmp_path):
    r = subprocess.run([sys.executable, "-c", SCRIPT, str(T3_DEMOS)], cwd=_REPO, env=_env(tmp_path),
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "WIRING OK" in r.stdout, r.stdout[-2000:] + r.stderr[-3000:]


def test_refuses_a_prior_dataset_other_than_the_bc_data(tmp_path):
    r = subprocess.run([sys.executable, "-c", SCRIPT, str(tmp_path)], cwd=_REPO, env=_env(tmp_path),
                       capture_output=True, text=True, timeout=600)
    assert r.returncode != 0 and "PRIOR_DATASET_ROOT must be the BC dataset" in r.stdout + r.stderr
