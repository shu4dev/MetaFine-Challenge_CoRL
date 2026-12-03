#!/usr/bin/env python3
"""Word guidance at evaluation on the P model (research iter-004): a guided look-pose probe, time-windowed guidance for
rollouts, and the two reports.

    python look/cfg.py run t3_pref4k_g2=<dir>@2 ...   # GPU: guided probe at the iter-003 probe states -> research/work/cfg/
    python look/cfg.py check                          # stage 1 safety check -> research/work/cfg/check.txt
    python look/cfg.py dev                            # stage 2 verdict from the dev runs in runs.tsv -> dev.txt
    tools/run_eval.py ... --guidance G --guidance-window look|post [--guidance-split 100]

Guidance is the teammates' tools/guidance.py (v = v(w) + g (v(w) - v(other word)), unchanged). window_guidance only
chooses which chunks use it.

Pre-registered rule (research/iterations/iter-004-cfg-pref.md, verbatim):
- Window split T = control step 100, from the training look demos only. G_look guides the chunks that start before
  step 100. G_post guides the chunks that start at step 100 or later.
- Stage 1, safety check on trossen (not a gate on choice). The iter-003 look-pose probe states, 2 words x 2 noises.
  - Plumbing: the batch-1 guided loop at g = 0 reproduces P 4k's plain probe chunks (max abs diff <= 1e-2 in normalised
    action units; the actual value is recorded). Sign: choice at g = -2 is below choice at g = 0. Either failing ->
    fix the code, no decision.
  - P 4k at g in {-2, 0, 1, 2, 4}. Bounds vs guided g = 0: median perpendicular arm residual <= 1.5x; mean overshoot past
    the instructed demo chunk along the own-other line (max(0, -s) under the own word, max(0, s - 1) under the other
    word, s unclipped) <= g = 0's + 0.10; mean |step-to-step gripper change| in the chunk <= 1.25x.
  - g_run = the largest g in {1, 2, 4} that passes all three bounds. None passes -> C12 KILL (guidance unsafe), C13.
  - Descriptive: per-sample choice and D_s at every g; plain P 4k vs P 2k D_s at g = 0 (saturation).
- Stage 2, two dev evals at g_run, each paired by episode with P g = 0 (runs/2026-11-21_182058).
  - Primary per arm: right count (g = 0: 61/200), exact McNemar on the discordant pairs vs g = 0.
  - Guardrails: `none` <= 66 and `both` <= 59.
  - An arm HELPS if right rises with p < 0.05 and both guardrails hold.
  - Mechanism, paired vs g = 0: first-approach accuracy p (g = 0: 0.622) and press rate after a wrong approach
    q = (wrong + both) / wrong-approach episodes (g = 0: 55/74 = 0.74). SHARP = G_look HELPS and p >= 0.72. VETO =
    G_post HELPS and q <= 0.59.
  - C12 PASS: any arm HELPS. KILL: neither arm raises right with p < 0.05 AND both arms have single-press acc. < 0.692
    (g = 0's 0.642 + 0.05). WEAK otherwise.
  - Held-out bar, fixed now: a P variant becomes the held-out candidate only with dev single-press acc. >= 0.85,
    `none` <= 66 and `both` <= 59.
Pre-registered iter-005 rule (research/iterations/iter-005-arm-cfg.md, verbatim; arm-only guidance, `arm_mask`):
- Stage 1 (kill gates, in order).
  1. CPU unit test of the mask: at g = 2 the guided velocity equals v0 on dims >= 7 and v0 + g (v0 - v1) on dims 0-6.
  2. Plumbing (trossen): arm-only g = 0 vs plain batch 1 within 1.5x the batch-1 vs batch-4 floor (99th percentile and
     median), as iter-004 settled.
  3. Probe (trossen, the iter-003/004 look-pose states) at g = 1 arm-only. KILL if the gripper mean |step-to-step change|
     is > 0.00525 (1.25x iter-004's g = 0 value 0.0042). Prediction: it falls from 0.0068 toward 0.0042.
  4. Overshoot and residual at g = 1 arm-only must reproduce iter-004's full-vector g = 1 values (0.053, 1.34) within
     +-10 % relative. Otherwise the mask is wrong (fix, no decision).
- Stage 2: (a) t3_pref_arm_g0 (g = 0, look window, comparator), (b) t3_pref_arm_glook (g = 1 arm-only, look window,
  primary), (c) t3_pref_arm_gpost (g = 1 arm-only, post window, descriptive only).
  - Primary: (b) vs (a), exact two-sided McNemar on right/200, alpha 0.05.
  - (b) HELPS if right rises with p < 0.05 AND wrong falls AND `none` rises by at most 5 AND the reopen rate <= 0.03.
  - C16 PASS: (b) HELPS. KILL: right in (b) does not exceed (a) (b <= c discordant) OR wrong does not fall. WEAK:
    anything else.
First approach = the slider the TCP first gets within 4 cm of (grasp points from dagger/work/diag/geometry_dev.json).
"""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "look"))
from pref import ARM, DATA, H, PROBE, masked  # noqa: E402

OUT = REPO / "research/work/cfg"
G0_RUN = "t3_pref"
ARMS = ("t3_pref_glook", "t3_pref_gpost")


def window_guidance(policy, window: str, split: int = 100) -> None:
    """After tools.guidance.enable_guidance: guide only the chunks that start before (look) or at/after (post) `split`."""
    model = policy.model
    guided, plain = model.sample_actions, type(model).sample_actions.__get__(model)
    n = [0]                                   # chunks sampled this episode; one sample_actions call per chunk

    def sample(*a, **kw):
        start = n[0] * policy.config.n_action_steps
        n[0] += 1
        return (guided if (start < split) == (window == "look") else plain)(*a, **kw)

    reset = policy.reset

    def reset_all(*a, **kw):                  # run_episode calls policy.reset() before every episode
        n[0] = 0
        return reset(*a, **kw)

    model.sample_actions, policy.reset = sample, reset_all


def arm_mask(policy, dims: int = ARM) -> None:
    """Before tools.guidance.enable_guidance (it captures model.denoise_step): in the batch-2 guided pass, copy row 0
    (real word) into row 1 (swapped word) outside the first `dims` dims, so v(w) - v(o) and the guidance are arm-only."""
    import torch
    model = policy.model
    step = model.denoise_step

    def masked(*a, **kw):
        v = step(*a, **kw)
        if v.shape[0] != 2:
            return v
        keep = torch.arange(v.shape[-1], device=v.device) < dims
        return torch.cat([v[:1], torch.where(keep, v[1:], v[:1])])

    model.denoise_step = masked


def run(specs: list[str]) -> None:
    import torch
    from cf_probe import OTHER, TASK
    from dagger.lora import load_policy
    from tools.guidance import enable_guidance
    from utils.eval_common import build_pi0_batch

    fr = np.load(PROBE / "frames.npz")
    OUT.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        name, _, rest = spec.partition("=")
        path, g, *arm = rest.split("@")       # <dir>@<g> or <dir>@<g>@arm
        if (OUT / f"{name}.npz").exists():
            print(f"[cfg] {name} exists, skipped")
            continue
        policy, pre, _ = load_policy(path)    # fresh load per spec: enable_guidance must not wrap itself
        if arm:
            arm_mask(policy)
        if g != "plain":                      # @plain: the same batch-1 loop without guidance (numerics floor)
            enable_guidance(policy, pre, float(g))
        dev = next(policy.parameters()).device
        chunks = np.zeros((len(fr["seed"]), 2, 2, H, 8), np.float32)      # state, word (own, other), noise
        for i in range(len(fr["seed"])):
            own = str(fr["colour"][i])
            noise = torch.randn((2, policy.config.chunk_size, policy.config.max_action_dim),
                                generator=torch.Generator().manual_seed(i))  # the noise look/cf_probe.py run uses
            for w, word in enumerate((own, OTHER[own])):
                batch = pre(build_pi0_batch(fr["state"][i][None], {"base_camera": fr["base"][i],
                                                                   "hand_camera": fr["hand"][i]}, TASK[word]))
                for k in range(2):
                    with torch.inference_mode():
                        a = policy.predict_action_chunk(batch, noise=noise[k:k + 1].to(dev))
                    chunks[i, w, k] = a[0, :H, :8].float().cpu().numpy()
            if (i + 1) % 50 == 0:
                print(f"[cfg] {name}: {i + 1}/{len(chunks)} states", flush=True)
        np.savez_compressed(OUT / f"{name}.npz", chunks=chunks, model=path, g=np.nan if g == "plain" else float(g))
        print(f"[cfg] {name} -> {OUT / f'{name}.npz'}", flush=True)
        del policy
        torch.cuda.empty_cache()


def measures(raw: np.ndarray, own: np.ndarray, cf0: np.ndarray, offset: np.ndarray) -> dict:
    """Per-state arrays (state, word, noise) on the masked region: unclipped s, choice, overshoot, residual, gripper."""
    c, cf, _ = masked(raw, own, cf0, offset)
    d = (cf - own)[:, None, None]
    s = ((c - own[:, None, None]) * d).sum((-1, -2)) / (d ** 2).sum((-1, -2))
    res = np.linalg.norm((c - own[:, None, None] - s[..., None, None] * d).reshape(*s.shape, -1), axis=-1) / \
        np.linalg.norm(d.reshape(len(d), 1, 1, -1), axis=-1)
    choice = np.stack([s[:, 0] < 0.5, s[:, 1] > 0.5], 1)
    over = np.stack([np.maximum(0, -s[:, 0]), np.maximum(0, s[:, 1] - 1)], 1)
    grip = np.abs(np.diff(raw[..., ARM], axis=-1)).mean(-1)
    return dict(s=s, choice=choice, over=over, res=res, grip=grip)


def check(n_boot: int = 2000) -> str:
    fr = np.load(PROBE / "frames.npz")
    st = json.loads((DATA / "meta/stats.json").read_text())["action"]
    norm = lambda a: (a - np.asarray(st["mean"], np.float32)) / np.asarray(st["std"], np.float32)  # noqa: E731
    own, cf0, off = norm(fr["own"]), norm(fr["cf"]), fr["offset"]
    b0, _, _ = masked(np.load(PROBE / "b0.npz")["chunks"], own, cf0, off)
    _, cf, _ = masked(b0, own, cf0, off)
    keep = np.linalg.norm((cf - own).reshape(len(own), -1), axis=1) > \
        2 * np.linalg.norm((b0[:, 0, 0] - b0[:, 0, 1]).reshape(len(b0), -1), axis=1)   # G2 as iter-003
    seeds = fr["seed"][keep]
    u = np.unique(seeds)
    rng = np.random.default_rng(0)
    boots = [np.concatenate([np.flatnonzero(seeds == x) for x in rng.choice(u, len(u))]) for _ in range(n_boot)]
    ci = lambda v: (v.mean(), *np.percentile([v[b].mean() for b in boots], [2.5, 97.5]))  # noqa: E731

    guided = {float(np.load(p)["g"]): np.load(p)["chunks"] for p in sorted(OUT.glob("t3_pref4k_g*.npz"))}
    b1 = OUT / "t3_pref4k_plain1.npz"
    plain = {n: np.load(PROBE / f"{n}.npz")["chunks"] for n in ("t3_pref4k", "t3_pref2k_run2")
             if (PROBE / f"{n}.npz").exists()}
    out = [f"states kept by G2 {int(keep.sum())} from {len(u)} scenes; guided g {sorted(guided)}"]
    for n, raw in plain.items():
        s = measures(raw, own, cf0, off)["s"][keep]
        out.append(f"plain {n:<15} D_s " + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*ci((s[:, 1] - s[:, 0]).mean(1))))
    if not {-2.0, 0.0, 1.0, 2.0, 4.0} <= guided.keys() or "t3_pref4k" not in plain:
        return _write(out + ["missing a guided g or plain t3_pref4k: no verdict"], "check.txt")
    diff = float(np.abs(guided[0.0] - plain["t3_pref4k"]).max())
    if b1.exists():                           # numerics floor: the same plain model, batch 1 vs batch 4
        p1 = np.load(b1)["chunks"]
        q = lambda x: "max {:.2e}, 99th pct {:.2e}, median {:.2e}".format(*np.percentile(np.abs(x), [100, 99, 50]))  # noqa: E731
        out += [f"floor plain batch 1 vs batch 4: {q(p1 - plain['t3_pref4k'])}",
                f"guided g=0 vs plain batch 1:   {q(guided[0.0] - p1)}"]
    m = {g: {k: v[keep] for k, v in measures(raw, own, cf0, off).items()} for g, raw in sorted(guided.items())}
    plumb = diff <= 1e-2
    if b1.exists():                           # amended after the first check (iter-004 §5): bf16 batch-shape floor
        pct = lambda x: np.percentile(np.abs(x), [99, 50])  # noqa: E731
        plumb = bool((pct(guided[0.0] - p1) <= 1.5 * pct(p1 - plain["t3_pref4k"])).all())
    out += [f"plumbing: max |guided g=0 - plain| {diff:.2e}; amended criterion (99th pct and median of guided g=0 vs "
            f"plain batch 1 <= 1.5x the batch-1 vs batch-4 floor) -> {'ok' if plumb else 'FAIL'}", "",
            f"{'g':>5}  choice [CI]              D_s     overshoot  residual  gripper  bounds"]
    base, ok = m[0.0], {}
    for g, x in m.items():
        bounds = (np.median(x["res"]) <= 1.5 * np.median(base["res"]),
                  x["over"].mean() <= base["over"].mean() + 0.10, x["grip"].mean() <= 1.25 * base["grip"].mean())
        ok[g] = all(bounds)
        out.append(f"{g:>5.1f}  " + "{:.3f} [{:.3f}, {:.3f}]".format(*ci(x["choice"].mean((1, 2))))
                   + f"  {(x['s'][:, 1] - x['s'][:, 0]).mean():+.3f}  {x['over'].mean():9.3f}  "
                   f"{np.median(x['res']):8.2f}  {x['grip'].mean():7.4f}  {'pass' if ok[g] else 'fail'} {bounds}")
    sign = -2.0 in m and m[-2.0]["choice"].mean() < base["choice"].mean()
    out.append(f"sign: choice(g=-2) < choice(g=0) -> {'ok' if sign else 'FAIL'}")
    if not plumb or not sign:
        return _write(out + ["stage 1: plumbing or sign failed -> fix the code, no decision"], "check.txt")
    g_run = max([g for g in (1.0, 2.0, 4.0) if ok.get(g)], default=None)
    out.append(f"stage 1: g_run = {g_run}" if g_run else "stage 1: no g passes the bounds -> C12 KILL (guidance unsafe)")
    return _write(out, "check.txt")


def check_arm() -> str:
    fr = np.load(PROBE / "frames.npz")
    st = json.loads((DATA / "meta/stats.json").read_text())["action"]
    norm = lambda a: (a - np.asarray(st["mean"], np.float32)) / np.asarray(st["std"], np.float32)  # noqa: E731
    own, cf0, off = norm(fr["own"]), norm(fr["cf"]), fr["offset"]
    b0, _, _ = masked(np.load(PROBE / "b0.npz")["chunks"], own, cf0, off)
    _, cf, _ = masked(b0, own, cf0, off)
    keep = np.linalg.norm((cf - own).reshape(len(own), -1), axis=1) > \
        2 * np.linalg.norm((b0[:, 0, 0] - b0[:, 0, 1]).reshape(len(b0), -1), axis=1)   # G2 as iter-003/004
    files = {n: OUT / f"{n}.npz" for n in ("t3_pref4k_arm_g0", "t3_pref4k_arm_g1", "t3_pref4k_plain1")}
    if not all(f.exists() for f in files.values()):
        return _write([f"missing {[n for n, f in files.items() if not f.exists()]}: no verdict"], "check_arm.txt")
    a0, a1, p1 = (np.load(f)["chunks"] for f in files.values())
    p4 = np.load(PROBE / "t3_pref4k.npz")["chunks"]
    pct = lambda x: np.percentile(np.abs(x), [99, 50])  # noqa: E731
    plumb = bool((pct(a0 - p1) <= 1.5 * pct(p1 - p4)).all())
    m = {k: v[keep] for k, v in measures(a1, own, cf0, off).items()}
    grip, over, res = m["grip"].mean(), m["over"].mean(), np.median(m["res"])
    arm_ok = abs(over / 0.053 - 1) <= 0.10 and abs(res / 1.34 - 1) <= 0.10
    out = [f"plumbing (arm g=0 vs plain batch 1, 99th pct / median {pct(a0 - p1).round(4)} vs floor "
           f"{pct(p1 - p4).round(4)}) -> {'ok' if plumb else 'FAIL'}",
           f"g=1 arm-only: choice {m['choice'].mean():.3f}  D_s {(m['s'][:, 1] - m['s'][:, 0]).mean():+.3f}  overshoot "
           f"{over:.3f}  residual {res:.2f}  gripper {grip:.4f} (iter-004: full g=1 0.0068, g=0 0.0042)",
           f"arm metrics reproduce iter-004 full g=1 (0.053, 1.34) within 10 % -> {'ok' if arm_ok else 'FAIL'}"]
    v = ("no decision (plumbing or mask check failed, fix the code)" if not (plumb and arm_ok) else
         "C16 KILL (gripper > 0.00525)" if grip > 0.00525 else "pass -> stage 2 at g = 1")
    return _write(out + [f"stage 1: {v}"], "check_arm.txt")


def scene_geometry() -> dict:
    """Grasp points per scene seed from every dagger/work/diag/geometry_*.json (dev, test, test2; disjoint seeds)."""
    geo = {}
    for f in sorted((REPO / "dagger/work/diag").glob("geometry_*.json")):
        geo.update(json.loads(f.read_text())["scenes"])
    return geo


def first_approach(run: Path, e) -> np.ndarray:
    """'R' / 'W' / 'never' per episode of `e` (dagger.analyze.load order)."""
    geo = scene_geometry()
    fa = []
    for (seed, colour), r in e.iterrows():
        tcp = np.load(run / r.traj_file)["tcp_pose"][:, :3]
        d = {k: np.linalg.norm(tcp - np.asarray(geo[str(seed)][k]["p"]), axis=1) for k in ("red", "blue")}
        near = np.flatnonzero(np.minimum(d["red"], d["blue"]) < 0.04)
        fa.append("never" if not len(near) else
                  "R" if (d["red"][near[0]] < d["blue"][near[0]]) == (colour == "red") else "W")
    return np.asarray(fa)


def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def dev() -> str:
    from dagger.analyze import load
    from dagger.significance import latest_runs
    runs = latest_runs(REPO / "dagger/work/runs.tsv")
    if G0_RUN not in runs:
        return _write([f"missing {G0_RUN}: no verdict"], "dev.txt")
    e0 = load(runs[G0_RUN])
    fa0 = first_approach(runs[G0_RUN], e0)
    rates = {k: [((fa0 == k) & (e0.outcome == o)).sum() / max((fa0 == k).sum(), 1) for o in ("right", "wrong")]
             for k in ("R", "W")}                                        # follow-through of g = 0, fixed

    def curve(p):
        (rr, rw), (wr, ww) = rates["R"], rates["W"]
        return (rr * p + wr * (1 - p)) / ((rr + rw) * p + (wr + ww) * (1 - p))

    out = [f"{'run':<15}{'right':>6}{'wrong':>6}{'both':>6}{'none':>6}{'SR':>7}{'acc':>7}{'p':>7}{'acc(p)':>8}{'q':>7}"
           f"  McNemar right vs g=0 (+/-, p)   wrong->right wrong->none right->both"]
    res = {}
    for n in (G0_RUN, *ARMS):
        if n not in runs:
            out.append(f"{n:<15} missing")
            continue
        e = load(runs[n]).loc[e0.index]
        fa = first_approach(runs[n], e)
        o, o0 = e.outcome.to_numpy(), e0.outcome.to_numpy()
        c = {k: int((o == k).sum()) for k in ("right", "wrong", "both", "none")}
        acc = c["right"] / max(c["right"] + c["wrong"], 1)
        p = (fa == "R").sum() / max((fa != "never").sum(), 1)
        q = np.isin(o[fa == "W"], ["wrong", "both"]).mean()
        b, cc = int(((o == "right") & (o0 != "right")).sum()), int(((o != "right") & (o0 == "right")).sum())
        pv = mcnemar(b, cc)
        up = b > cc and pv < 0.05                                       # right rises vs g = 0
        res[n] = dict(acc=acc, p=p, q=q, pv=pv, up=up, helps=up and c["none"] <= 66 and c["both"] <= 59, **c)
        out.append(f"{n:<15}{c['right']:>6}{c['wrong']:>6}{c['both']:>6}{c['none']:>6}{e.success.mean():>7.3f}"
                   f"{acc:>7.3f}{p:>7.3f}{curve(p):>8.3f}{q:>7.3f}  +{b}/-{cc}, p={pv:.4f}{'':>14}"
                   f"{((o0 == 'wrong') & (o == 'right')).sum():>6}{((o0 == 'wrong') & (o == 'none')).sum():>12}"
                   f"{((o0 == 'right') & (o == 'both')).sum():>12}")
    if not all(a in res for a in ARMS):
        return _write(out + ["missing an arm: no verdict"], "dev.txt")
    lk, po = res[ARMS[0]], res[ARMS[1]]
    labels = [x for x, y in (("SHARP", lk["helps"] and lk["p"] >= 0.72), ("VETO", po["helps"] and po["q"] <= 0.59)) if y]
    v = ("PASS" if lk["helps"] or po["helps"] else
         "KILL" if not (lk["up"] or po["up"]) and lk["acc"] < 0.692 and po["acc"] < 0.692 else "WEAK")
    out += ["", *(f"{n}: {'HELPS' if r['helps'] else 'no'}" for n, r in res.items() if n != G0_RUN),
            f"C12: {v}" + (f" ({', '.join(labels)})" if labels else ""),
            *(f"held-out candidate: {n}" for n, r in res.items() if n != G0_RUN and r["acc"] >= 0.85
              and r["none"] <= 66 and r["both"] <= 59)]
    return _write(out, "dev.txt")


def dev_arm() -> str:
    from dagger.analyze import load
    from dagger.significance import latest_runs
    runs = latest_runs(REPO / "dagger/work/runs.tsv")
    names = ("t3_pref_arm_g0", "t3_pref_arm_glook", "t3_pref_arm_gpost", G0_RUN)
    if not all(n in runs for n in names[:2]):
        return _write([f"missing {[n for n in names[:2] if n not in runs]}: no verdict"], "dev_arm.txt")
    ref = load(runs[names[0]])
    out = [f"{'run':<19}{'right':>6}{'wrong':>6}{'both':>6}{'none':>6}{'SR':>7}{'acc':>7}{'p':>7}{'q':>7}{'reopen':>8}"
           "  vs t3_pref_arm_g0: right +/-, McNemar p"]
    r = {}
    for n in names:
        if n not in runs:
            out.append(f"{n:<19} missing")
            continue
        e = load(runs[n]).loc[ref.index]
        fa, o, o0 = first_approach(runs[n], e), e.outcome.to_numpy(), ref.outcome.to_numpy()
        w = [np.load(runs[n] / t)["qpos"][:, 7:9].sum(1) for t in e.traj_file]
        c = {k: int((o == k).sum()) for k in ("right", "wrong", "both", "none")}
        b, cc = int(((o == "right") & (o0 != "right")).sum()), int(((o != "right") & (o0 == "right")).sum())
        r[n] = dict(b=b, c=cc, pv=mcnemar(b, cc), reopen=np.mean([(x - np.minimum.accumulate(x)).max() > 0.02 for x in w]),
                    **c)
        out.append(f"{n:<19}{c['right']:>6}{c['wrong']:>6}{c['both']:>6}{c['none']:>6}{e.success.mean():>7.3f}"
                   f"{c['right'] / max(c['right'] + c['wrong'], 1):>7.3f}"
                   f"{(fa == 'R').sum() / max((fa != 'never').sum(), 1):>7.3f}"
                   f"{np.isin(o[fa == 'W'], ['wrong', 'both']).mean():>7.3f}{r[n]['reopen']:>8.3f}  +{b}/-{cc}, "
                   f"p={r[n]['pv']:.4f}")
    a, x = r[names[0]], r[names[1]]
    helps = (x["b"] > x["c"] and x["pv"] < 0.05 and x["wrong"] < a["wrong"] and x["none"] <= a["none"] + 5
             and x["reopen"] <= 0.03)
    v = "PASS" if helps else "KILL" if x["b"] <= x["c"] or x["wrong"] >= a["wrong"] else "WEAK"
    out += ["", f"C16: {v} (t3_pref_arm_glook vs t3_pref_arm_g0; t3_pref_arm_gpost and {G0_RUN} descriptive; the "
            f"{G0_RUN} row's +/- is the numerics floor of the guided path)"]
    return _write(out, "dev_arm.txt")


def _write(out: list[str], name: str) -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    text = "\n".join(out) + "\n"
    (OUT / name).write_text(text)
    print(text)
    return text


if __name__ == "__main__":
    {"run": lambda: run(sys.argv[2:]), "check": check, "dev": dev, "check_arm": check_arm, "dev_arm": dev_arm}[sys.argv[1]]()
