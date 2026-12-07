"""Paired, scene-level analysis of T3 and T4 run folders (``tools/run_eval.py`` output).

A *model* is a list of run folders: one per training seed and/or torch (sampling) seed, all on the
same scene seeds. The unit of resampling is the scene, since both colours of a scene and all runs
of a model share it. Everything here reads CSV / npz only (no simulator, no GPU).

Per episode: outcome (right / wrong / both / none), success, completion time, and smoothness of
the end-effector path and of the arm actions, for the whole episode and split at the first
gripper-close command into ``approach`` and ``press`` (``final_study.stages``).

T4 (``put_blocks_into_boxes``): the outcome is which cube ended in the left box (right / wrong /
none; no "both"), ``progress`` = official stage / 3 (the Behavior metric), and the gripper's
open/closed runs give every approach and transport (``final_study.stages.gripper_segments``).
Motion of the first pick-and-place (``*_approach``, ``ldlj_transport1``) is compared on units where
both models placed the first cube (``first_done``: stage >= 1), whole-episode motion on units both
solved. In T3 ``first_done`` is ``success``, so the T3 numbers are unchanged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

from final_study.stages import first_close, gripper_segments
from tools.make_report import log_dimensionless_jerk, sparc  # the team's definitions (midterm numbers)

TRUE = {"true", "1", "1.0", "yes"}
OUTCOMES = ("right", "wrong", "both", "none")
MOTION_COLS = ("rough", "ldlj", "sparc", "rough_approach", "ldlj_approach", "sparc_approach",
               "ldlj_press", "rough_press", "time_approach_s", "completion_time_s",
               "ldlj_approach_all", "ldlj_transport", "ldlj_transport1", "rough_transport")
HIGHER_IS_SMOOTHER = {"ldlj", "sparc", "ldlj_approach", "sparc_approach", "ldlj_press", "ldlj_approach_all",
                      "ldlj_transport", "ldlj_transport1"}
# metrics of the first approach / pick-and-place: compared on units where both models got that far
FIRST_CYCLE_COLS = {"rough_approach", "ldlj_approach", "sparc_approach", "time_approach_s", "ldlj_transport1"}


def _truthy(v) -> bool:
    return str(v).strip().lower() in TRUE


def outcome(variant: str, red: bool, blue: bool) -> str:
    target, other = (red, blue) if variant.strip().lower() == "red" else (blue, red)
    return "both" if target and other else "right" if target else "wrong" if other else "none"


def outcome_t4(variant: str, cube_in_left) -> str:
    """T4: ``cube_in_left`` is a colour, "none" or "multi:<colours>" (eval/eval_put_blocks.py)."""
    left = str(cube_in_left).strip().lower()
    if left == variant.strip().lower():
        return "right"
    return "wrong" if left in ("red", "blue", "green") or left.startswith("multi:") else "none"


# --------------------------------------------------------------------------- #
# Episodes                                                                    #
# --------------------------------------------------------------------------- #

def _path_metrics(pos: np.ndarray, dt: float) -> tuple[float, float]:
    if len(pos) < 6:
        return float("nan"), float("nan")
    speed = np.linalg.norm(np.diff(pos, axis=0), axis=1) / dt
    return log_dimensionless_jerk(pos, dt), sparc(speed, dt)


def _rough(a: np.ndarray) -> float:
    return float(np.abs(np.diff(a, 2, axis=0)).mean()) if len(a) >= 3 else float("nan")


def _nanmean(x: list[float]) -> float:
    x = [v for v in x if np.isfinite(v)]
    return float(np.mean(x)) if x else float("nan")


def episode_metrics(npz_path: Path) -> dict:
    z = np.load(npz_path)
    a = np.asarray(z["action"], dtype=np.float64)
    pos = np.asarray(z["tcp_pose"], dtype=np.float64)[:, :3]
    dt = float(z["dt"])
    n = min(len(a), len(pos))
    a, pos = a[:n], pos[:n]
    has_gripper = a.ndim == 2 and a.shape[1] > 7
    close = first_close(a) if has_gripper else n
    ldlj, sp = _path_metrics(pos, dt)
    ldlj_a, sp_a = _path_metrics(pos[:close], dt)
    ldlj_p, _ = _path_metrics(pos[close:], dt)
    arm = a[:, :7]
    # every approach (an open run that ends in a close) and every transport (a closed run), each its
    # own movement: LDLJ per segment, then the mean over segments
    segs = gripper_segments(a) if has_gripper else []
    appr = [(s, e) for i, (k, s, e) in enumerate(segs) if k == "open" and i + 1 < len(segs)]
    trans = [(s, e) for k, s, e in segs if k == "closed"]
    return {"rough": _rough(arm), "ldlj": ldlj, "sparc": sp,
            "rough_approach": _rough(arm[:close]), "ldlj_approach": ldlj_a, "sparc_approach": sp_a,
            "ldlj_press": ldlj_p, "rough_press": _rough(arm[close:]), "time_approach_s": close * dt,
            "closed_gripper": close < n,
            "ldlj_approach_all": _nanmean([_path_metrics(pos[s:e], dt)[0] for s, e in appr]),
            "ldlj_transport": _nanmean([_path_metrics(pos[s:e], dt)[0] for s, e in trans]),
            "ldlj_transport1": _path_metrics(pos[trans[0][0]:trans[0][1]], dt)[0] if trans else float("nan"),
            "rough_transport": _nanmean([_rough(arm[s:e]) for s, e in trans]),
            "n_closes": len(trans)}


def load_run(run_dir: Path, with_motion: bool = True) -> pd.DataFrame:
    """Understanding-protocol episodes of one run folder, one row each."""
    run_dir = Path(run_dir)
    e = pd.read_csv(run_dir / "episodes.csv")
    if "protocol" in e:
        e = e[e["protocol"] == "understanding"]
    if e.empty:
        raise ValueError(f"{run_dir}: no understanding-protocol episodes")
    info = json.loads((run_dir / "run.json").read_text()) if (run_dir / "run.json").exists() else {}
    args = info.get("eval_passthrough_args") or []
    torch_seed = args[args.index("--torch-seed") + 1] if "--torch-seed" in args else ""
    rows = []
    for _, r in e.iterrows():
        row = {"run": str(run_dir), "torch_seed": torch_seed, "scene": int(r["seed"]),
               "variant": str(r["variant"]), "unit": f"{int(r['seed'])}-{r['variant']}",
               "success": _truthy(r["success"]), "completion_time_s": float(r["completion_time_s"])}
        row["first_done"] = row["success"]
        if {"red_toggled", "blue_toggled"} <= set(r.index):
            row["outcome"] = outcome(str(r["variant"]), _truthy(r["red_toggled"]), _truthy(r["blue_toggled"]))
        if "cube_in_left" in r.index:  # T4
            row["outcome"] = outcome_t4(str(r["variant"]), r["cube_in_left"])
        if "stage_id" in r.index and pd.notna(r["stage_id"]):  # T4: stages 0-3, success = 3
            row["progress"] = float(r["stage_id"]) / 3.0
            row["first_done"] = float(r["stage_id"]) >= 1
        if with_motion and isinstance(r.get("traj_file"), str) and (run_dir / r["traj_file"]).exists():
            row.update(episode_metrics(run_dir / r["traj_file"]))
        rows.append(row)
    return pd.DataFrame(rows)


def find_runs(patterns: list[str]) -> list[Path]:
    """Run folders matching glob patterns; a folder without episodes.csv is searched recursively."""
    import glob

    out: list[Path] = []
    for pat in patterns:
        for m in map(Path, sorted(glob.glob(pat))):
            if (m / "episodes.csv").exists():
                out.append(m)
            elif m.is_dir():
                out.extend(sorted(c.parent for c in m.rglob("episodes.csv")))
    return sorted(set(out))


# --------------------------------------------------------------------------- #
# Statistics                                                                  #
# --------------------------------------------------------------------------- #

def _boot_idx(n: int, b: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, n, size=(b, n))


def scene_bootstrap_mean(df: pd.DataFrame, col: str, b: int, rng) -> tuple[float, float, float]:
    """Mean of ``col`` over episodes; 95% CI resampling scenes."""
    per_scene = df.groupby("scene")[col].agg(["sum", "count"])
    s, c = per_scene["sum"].to_numpy(float), per_scene["count"].to_numpy(float)
    idx = _boot_idx(len(s), b, rng)
    boots = s[idx].sum(1) / c[idx].sum(1)
    return float(s.sum() / c.sum()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_scene_diff(model: pd.DataFrame, ref: pd.DataFrame, col: str, b: int, rng) -> dict:
    """Mean over shared scenes of (model scene mean - ref scene mean), bootstrap CI, sign-flip p."""
    m = model.groupby("scene")[col].mean()
    r = ref.groupby("scene")[col].mean()
    shared = m.index.intersection(r.index)
    d = (m.loc[shared] - r.loc[shared]).to_numpy(float)
    if len(d) == 0:
        return {"n_scenes": 0}
    boots = d[_boot_idx(len(d), b, rng)].mean(1)
    flips = rng.choice([-1.0, 1.0], size=(max(b, 10000), len(d)))
    null = np.abs((flips * d).mean(1))
    p = float((np.sum(null >= abs(d.mean()) - 1e-12) + 1) / (len(null) + 1))
    out = {"n_scenes": int(len(d)), "diff": float(d.mean()), "lo": float(np.percentile(boots, 2.5)),
           "hi": float(np.percentile(boots, 97.5)), "p": p}
    runs_m, runs_r = model["run"].nunique(), ref["run"].nunique()
    if runs_m == 1 and runs_r == 1:  # single runs: episode-level McNemar, as at the midterm
        j = model.set_index("unit")[col].astype(bool).to_frame("m").join(
            ref.set_index("unit")[col].astype(bool).to_frame("r"), how="inner")
        gained, lost = int((j.m & ~j.r).sum()), int((~j.m & j.r).sum())
        out.update(gained=gained, lost=lost,
                   p_mcnemar=float(binomtest(gained, gained + lost).pvalue) if gained + lost else 1.0)
    return out


def paired_motion(model: pd.DataFrame, ref: pd.DataFrame, col: str, b: int, rng) -> dict:
    """Units (scene x colour) that both models solved at least once; per unit the mean over its
    successful episodes. Medians of both, median paired difference with a scene bootstrap CI,
    Wilcoxon signed-rank p."""
    if col not in model or col not in ref:
        return {"n_units": 0}
    done = "first_done" if col in FIRST_CYCLE_COLS and "first_done" in model and "first_done" in ref else "success"
    pick = lambda df: df[df[done].astype(bool)].groupby(["scene", "unit"])[col].mean().dropna()  # noqa: E731
    m, r = pick(model), pick(ref)
    shared = m.index.intersection(r.index)
    if len(shared) < 2:
        return {"n_units": int(len(shared))}
    d = (m.loc[shared] - r.loc[shared])
    scenes = d.index.get_level_values("scene").to_numpy()
    uniq, inv = np.unique(scenes, return_inverse=True)
    dv = d.to_numpy(float)
    groups = [dv[inv == k] for k in range(len(uniq))]
    boots = np.array([np.median(np.concatenate([groups[k] for k in idx]))
                      for idx in _boot_idx(len(groups), b, rng)])
    p = float(wilcoxon(dv).pvalue) if np.any(dv != 0) else 1.0
    return {"n_units": int(len(shared)), "ref_median": float(np.median(r.loc[shared])),
            "model_median": float(np.median(m.loc[shared])), "median_diff": float(np.median(dv)),
            "lo": float(np.percentile(boots, 2.5)), "hi": float(np.percentile(boots, 97.5)), "p": p}


# --------------------------------------------------------------------------- #
# Model summary and comparison                                                #
# --------------------------------------------------------------------------- #

@dataclass
class ModelResult:
    name: str
    runs: list[str]
    episodes: pd.DataFrame
    summary: dict = field(default_factory=dict)
    vs_ref: dict = field(default_factory=dict)


def summarise(name: str, eps: pd.DataFrame, b: int, rng) -> dict:
    out = {"n_runs": int(eps["run"].nunique()), "n_episodes": int(len(eps)), "n_scenes": int(eps["scene"].nunique())}
    out["success"] = scene_bootstrap_mean(eps.assign(_v=eps["success"].astype(float)), "_v", b, rng)
    if "outcome" in eps:
        for o in OUTCOMES:
            out[o] = scene_bootstrap_mean(eps.assign(_v=(eps["outcome"] == o).astype(float)), "_v", b, rng)
    if "progress" in eps:
        out["progress"] = scene_bootstrap_mean(eps, "progress", b, rng)
    return out


def compare(model: pd.DataFrame, ref: pd.DataFrame, b: int, rng, margin: float, target: float,
            time_tol: float = 0.0, jerk_cols: tuple[str, ...] = ("ldlj_approach",)) -> dict:
    res = {"success": paired_scene_diff(model.assign(_v=model["success"].astype(float)),
                                        ref.assign(_v=ref["success"].astype(float)), "_v", b, rng)}
    if "outcome" in model and "outcome" in ref:
        res["right"] = paired_scene_diff(model.assign(_v=(model["outcome"] == "right").astype(float)),
                                         ref.assign(_v=(ref["outcome"] == "right").astype(float)), "_v", b, rng)
    if "progress" in model and "progress" in ref:
        res["progress"] = paired_scene_diff(model, ref, "progress", b, rng)
    for col in MOTION_COLS:
        res[col] = paired_motion(model, ref, col, b, rng)
    res["target"] = abstract_target(res, margin, target, time_tol, jerk_cols)
    return res


def abstract_target(res: dict, margin: float, target: float, time_tol: float = 0.0,
                    jerk_cols: tuple[str, ...] = ("ldlj_approach",)) -> dict:
    """The abstract's goal: success at least the reference's (non-inferiority margin ``margin``),
    median dimensionless jerk down by >= ``target`` in every stage of ``jerk_cols`` (T3: the approach;
    T4: ``ldlj_approach_all`` and ``ldlj_transport``, "approach and transport"), median completion time
    not up by more than the fraction ``time_tol`` (0: not up at all).

    Dimensionless jerk = exp(-LDLJ), so the ratio of medians is exp(-(LDLJ_model - LDLJ_ref)).
    """
    s, t = res["success"], res.get("completion_time_s", {})
    js = {c: res.get(c, {}) for c in jerk_cols}
    if "lo" not in s or "model_median" not in t or any("model_median" not in j for j in js.values()):
        return {"verdict": "n/a"}
    reductions = {c: 1 - float(np.exp(-(j["model_median"] - j["ref_median"]))) for c, j in js.items()}
    reduction = reductions[jerk_cols[0]]
    success = "yes" if s["lo"] >= -margin else ("no" if s["hi"] < -margin else "inconclusive")
    jerk_ok = all(r >= target for r in reductions.values())
    time_ok = t["model_median"] <= t["ref_median"] * (1 + time_tol)
    if success == "yes" and jerk_ok and time_ok:
        verdict = "met"
    elif success == "inconclusive" and jerk_ok and time_ok:
        verdict = "inconclusive (success)"
    else:
        verdict = "not met"
    return {"approach_dj_reduction": reduction, "dj_reduction": reductions, "success_noninferior": success,
            "time_not_increased": bool(time_ok), "verdict": verdict, "margin": margin, "target": target,
            "time_tol": time_tol}


def run_comparison(models: dict[str, list[Path]], ref: str, b: int = 5000, seed: int = 0,
                   margin: float = 0.05, target: float = 0.20, time_tol: float = 0.0,
                   jerk_cols: tuple[str, ...] = ("ldlj_approach",)) -> list[ModelResult]:
    if ref not in models:
        raise ValueError(f"reference {ref!r} is not among the models {list(models)}")
    rng = np.random.default_rng(seed)
    results = []
    for name, runs in models.items():
        if not runs:
            raise ValueError(f"model {name!r}: no run folders found")
        eps = pd.concat([load_run(r) for r in runs], ignore_index=True)
        results.append(ModelResult(name, [str(r) for r in runs], eps, summarise(name, eps, b, rng)))
    ref_eps = next(r.episodes for r in results if r.name == ref)
    scene_sets = {r.name: set(r.episodes["scene"]) for r in results}
    for r in results:
        if scene_sets[r.name] != scene_sets[ref]:
            print(f"[compare] warning: {r.name} and {ref} share {len(scene_sets[r.name] & scene_sets[ref])} "
                  f"of {len(scene_sets[ref])} scenes; paired stats use the shared ones")
        if r.name != ref:
            r.vs_ref = compare(r.episodes, ref_eps, b, rng, margin, target, time_tol, jerk_cols)
    return results


# --------------------------------------------------------------------------- #
# Output                                                                      #
# --------------------------------------------------------------------------- #

def _ci(t) -> str:
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def _diff(d: dict) -> str:
    if "diff" not in d:
        return "-"
    s = f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] p={d['p']:.3g}"
    if "gained" in d:
        s += f" (+{d['gained']}/-{d['lost']}, McNemar p={d['p_mcnemar']:.3g})"
    return s


def _motion(d: dict, fmt: str) -> str:
    if "model_median" not in d:
        return "-"
    return f"{d['model_median']:{fmt}} vs {d['ref_median']:{fmt}} (p={d['p']:.2g})"


def markdown(results: list[ModelResult], ref: str) -> str:
    lines = [f"Reference: **{ref}**. CIs are 95% scene-bootstrap intervals; p-values are scene-level "
             "sign-flip tests (success) and Wilcoxon signed-rank tests (motion, units both models solved).", ""]
    prog = all("progress" in r.summary for r in results)  # T4
    lines += ["| Model | runs / episodes | SR | Right-only | wrong / both / none | dSR vs ref | dRight-only vs ref |"
              + (" stage progress | dProgress vs ref |" if prog else ""),
              "| --- | --- | --- | --- | --- | --- | --- |" + (" --- | --- |" if prog else "")]
    for r in results:
        s = r.summary
        wbn = " / ".join(f"{s[o][0]:.2f}" for o in ("wrong", "both", "none")) if "wrong" in s else "-"
        right = _ci(s["right"]) if "right" in s else "-"
        lines.append(f"| {r.name} | {s['n_runs']} / {s['n_episodes']} | {_ci(s['success'])} | {right} | {wbn} | "
                     f"{_diff(r.vs_ref.get('success', {})) if r.vs_ref else 'ref'} | "
                     f"{_diff(r.vs_ref.get('right', {})) if r.vs_ref else 'ref'} |"
                     + (f" {_ci(s['progress'])} | {_diff(r.vs_ref.get('progress', {})) if r.vs_ref else 'ref'} |"
                        if prog else ""))
    lines += ["", "Motion on units both solved (this model vs reference; LDLJ/SPARC closer to 0 = smoother, "
              "roughness lower = smoother; T4: approach = the first approach, on units where both placed "
              "the first cube; transport = mean over the episode's transports):", "",
              "| Model | units | roughness | LDLJ approach | LDLJ transport | LDLJ whole | SPARC whole | time (s) | "
              "jerk reduction | abstract target |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in results:
        if not r.vs_ref:
            continue
        v = r.vs_ref
        t = v["target"]
        red = (", ".join(f"{c.removeprefix('ldlj_')} {x:.0%}" for c, x in t["dj_reduction"].items())
               if "dj_reduction" in t else "-")
        lines.append(f"| {r.name} | {v['rough'].get('n_units', 0)} | {_motion(v['rough'], '.4f')} | "
                     f"{_motion(v['ldlj_approach'], '.2f')} | {_motion(v['ldlj_transport'], '.2f')} | "
                     f"{_motion(v['ldlj'], '.2f')} | "
                     f"{_motion(v['sparc'], '.2f')} | {_motion(v['completion_time_s'], '.2f')} | {red} | "
                     f"{t['verdict']} |")
    return "\n".join(lines) + "\n"


def write_outputs(results: list[ModelResult], ref: str, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    md = markdown(results, ref)
    (out / "summary.md").write_text(md, encoding="utf-8")
    pd.concat([r.episodes.assign(model=r.name) for r in results], ignore_index=True).to_csv(
        out / "episodes.csv", index=False)
    (out / "summary.json").write_text(json.dumps(
        {"reference": ref, "models": {r.name: {"runs": r.runs, "summary": r.summary, "vs_ref": r.vs_ref}
                                      for r in results}}, indent=2, default=float) + "\n", encoding="utf-8")
    return out / "summary.md"
