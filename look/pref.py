#!/usr/bin/env python3
"""Counterfactual preference optimization (research iter-003): word pairs at the look pose, and the S1 probe.

    python look/pref.py pairs                       # CPU: pair states of the look demos -> research/work/pref/pairs.json
    python look/pref.py frames                      # CPU: probe states (pair-held-out scenes) -> probe/frames.npz
    python look/pref.py run b0=<dir> t3_pref2k=<dir> ...   # GPU: 2 noises x 2 words per state (look/cf_probe.py run)
    python look/pref.py report                      # anchors, D_s, S1 verdict -> probe/report.txt
    python look/pref.py s2 [t3_pref]                # S2 verdict from the dev runs in runs.tsv -> s2.txt

A pair state is (scene, offset o): the frame o steps before the divergence frame (look/contrast_mask.py) of the red
and of the blue demo of the same scene. During the 37-frame pause both demos have identical states, so the frame and
the two 50-step chunks (the red demo's, the blue demo's) form a same-observation word pair. The preference loss is
look/pref_loss.py.

Pre-registered S1 rule (research/iterations/iter-003-cf-pref.md, verbatim):
- Probe states: pair-held-out scenes x both colours x offsets {2, 12, 24}. s = <c - own, other - own> / |other -
  own|^2 over chunk steps >= o and the 7 arm dims, clipped to [-0.5, 1.5]. D_s = mean[s(other word) - s(own word)],
  95 % CI by a joint scene bootstrap. G2 as in iter-002 (expert gap > 2x B0's noise spread).
- Anchors measured with the same probe before the gate: B0, t3_look_h, t3_lookc (hinge 4k, merged).
- PASS: D_s(P) CI lower > max(CI upper of B0, CI upper of t3_look_h) AND D_s(P) >= 0.5 D_s(t3_lookc).
  Otherwise KILL (stop training).
- If D_s(t3_lookc) <= max(CI upper of B0, t3_look_h), the hinge shows no arm-only word effect at the look pose: the
  second condition is then void, and this is recorded as a finding about the hinge.
- A 1000-step read on train-pair states is a plumbing check only (D_s about 0 there = bug, not a verdict).
Model names the report expects: b0, t3_look_h, t3_lookc, t3_pref2k (+ any other, descriptive).

Pre-registered S2 rule (verbatim):
- S2 rollout gate at 4000 steps, dev (100 scenes x 2, torch seed 0), paired by scene. Single-press acc. CI by scene
  bootstrap over single-press episodes.
  - PASS: acc. CI lower > 0.659 (`t3_look12k` dev) AND paired dSR vs `t3_look_h` CI lower > 0 AND `none` <= 45/200.
  - KILL: acc. CI upper <= 0.659.
  - WEAK: anything else.
  - STRONG (descriptive): acc. >= 0.90 and SR >= 0.655 (`t3_lookc_ft6k` dev).
  - Descriptive: gripper reopen rate and the lowest TCP point in `none` episodes.
Reopen = the gripper width rises > 2 cm above its running minimum (dagger/diagnose.py's segment threshold). Lowest
point = min over the episode of the TCP height above the target grasp point along the approach axis, cm.
"""
from __future__ import annotations

import glob
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "look"))
DATA = REPO / "look/work/look/dataset"
OUT = REPO / "research/work/pref"
PROBE = OUT / "probe"
H = 50                     # pi0 chunk
ARM = 7
PAUSE_OFFSETS = range(37)  # o = 0..36 frames before the divergence frame (the pause is 37 frames in every demo)
PROBE_OFFSETS = (2, 12, 24)


def held_out(seed: int) -> bool:
    return int(hashlib.sha1(str(seed).encode()).hexdigest(), 16) % 5 == 0


def _episodes():
    from contrast_mask import diverge_frames
    names = json.loads((DATA.parent / "segments/t3_segments.json").read_text())    # one per episode: <colour>_<seed>_t000
    files = sorted(glob.glob(str(DATA / "data/*/*.parquet")))
    df = pd.concat([pd.read_parquet(f, columns=["index", "episode_index", "observation.state", "action"])
                    for f in files]).sort_values("index")
    eps = {}
    for ep, g in df.groupby("episode_index"):
        a = np.stack(g["action"].values)
        eps[int(ep)] = dict(start=int(g["index"].iloc[0]), state=np.stack(g["observation.state"].values), act=a,
                            div=diverge_frames(a, 0.01)[1])
    scenes = defaultdict(dict)
    for ep, n in enumerate(names):
        colour, seed, _ = n.split("_")
        scenes[int(seed)][colour] = ep
    return eps, {s: v for s, v in scenes.items() if len(v) == 2}


def pairs() -> None:
    eps, scenes = _episodes()
    rec = {"train": [], "held": []}
    for seed, v in sorted(scenes.items()):
        r, b = eps[v["red"]], eps[v["blue"]]
        for o in PAUSE_OFFSETS:
            fr, fb = r["div"] - o, b["div"] - o
            assert np.abs(r["state"][fr] - b["state"][fb]).max() < 1e-6, f"scene {seed} o={o}: states differ"
            assert len(r["act"]) - fr >= H and len(b["act"]) - fb >= H, f"scene {seed} o={o}: chunk padded"
            rec["held" if held_out(seed) else "train"].append([r["start"] + fr, b["start"] + fb, o, seed])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pairs.json").write_text(json.dumps(rec) + "\n")
    n_held = len({p[3] for p in rec["held"]})
    print(f"[pref] {len(scenes)} scenes with both colours: {len(rec['train'])} train / {len(rec['held'])} held-out "
          f"pair states ({n_held} held-out scenes) -> {OUT / 'pairs.json'}")


def frames() -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    eps, scenes = _episodes()
    ds = LeRobotDataset(DATA.name, root=DATA, video_backend="pyav")
    img = lambda x: (x.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)  # noqa: E731
    rec = defaultdict(list)
    for seed, v in sorted(scenes.items()):
        if not held_out(seed):
            continue
        for colour, other in (("red", "blue"), ("blue", "red")):
            e, x = eps[v[colour]], eps[v[other]]
            for o in PROBE_OFFSETS:
                f, fx = e["div"] - o, x["div"] - o
                item = ds[e["start"] + f]
                for k, val in (("state", e["state"][f].astype(np.float32)), ("own", e["act"][f:f + H]),
                               ("cf", x["act"][fx:fx + H]), ("seed", seed), ("colour", colour), ("offset", o),
                               ("base", img(item["observation.images.base_camera"])),
                               ("hand", img(item["observation.images.hand_camera"]))):
                    rec[k].append(val)
    PROBE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROBE / "frames.npz", **{k: np.stack(v) if k in ("state", "own", "cf", "base", "hand")
                                                 else np.asarray(v) for k, v in rec.items()})
    print(f"[pref] {len(rec['seed'])} probe states from {len(set(rec['seed']))} scenes -> {PROBE / 'frames.npz'}")


def run(specs: list[str]) -> None:
    import cf_probe
    cf_probe.OUT, cf_probe.H = PROBE, H      # same sampling, prompts check and seeding as iter-002, 50-step chunks
    cf_probe.run(specs)


def masked(chunks: np.ndarray, own: np.ndarray, cf: np.ndarray, offset: np.ndarray):
    """Keep chunk steps >= offset and the arm dims: elsewhere chunk and CF are set to own, so they add nothing."""
    m = (np.arange(H)[None, :, None] >= offset[:, None, None]) & (np.arange(8)[None, None] < ARM)
    return own[:, None, None] + m[:, None, None] * (chunks - own[:, None, None]), own + m * (cf - own), m


def report(n_boot: int = 2000) -> str:
    from cf_probe import scores
    fr = np.load(PROBE / "frames.npz")
    st = json.loads((DATA / "meta/stats.json").read_text())["action"]
    norm = lambda a: (a - np.asarray(st["mean"], np.float32)) / np.asarray(st["std"], np.float32)  # noqa: E731
    own, cf0 = norm(fr["own"]), norm(fr["cf"])
    models = {p.stem: np.load(p)["chunks"] for p in sorted(PROBE.glob("*.npz")) if p.stem != "frames"}
    if "b0" not in models:
        return _write(["missing model b0 (G2 needs its noise spread): no verdict"])
    _, cf, _ = masked(models["b0"], own, cf0, fr["offset"])
    gap = np.linalg.norm((cf - own).reshape(len(own), -1), axis=1)
    b0, _, _ = masked(models["b0"], own, cf0, fr["offset"])
    spread = np.linalg.norm((b0[:, 0, 0] - b0[:, 0, 1]).reshape(len(b0), -1), axis=1)
    keep = gap > 2 * spread                                               # G2
    seeds = fr["seed"][keep]
    useeds = np.unique(seeds)
    rng = np.random.default_rng(0)
    boots = [np.concatenate([np.flatnonzero(seeds == u) for u in rng.choice(useeds, len(useeds))])
             for _ in range(n_boot)]

    def ci(v):
        b = np.array([v[i].mean() for i in boots])
        return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))

    out = [f"states {len(gap)}, kept by G2 {int(keep.sum())} from {len(useeds)} scenes "
           f"(expert gap / B0 noise median {np.median(gap / np.maximum(spread, 1e-9)):.2f})"]
    ds = {}
    for n, raw in models.items():
        c, _, _ = masked(raw, own, cf0, fr["offset"])
        s, r = scores(c, own, cf)
        ds[n] = (s[:, 1] - s[:, 0]).mean(1)[keep]
        word = np.abs(raw[keep, 0, 0] - raw[keep, 1, 0])                    # unmasked word effect, all dims
        noise = np.abs(raw[keep, 0, 0] - raw[keep, 0, 1])
        out.append(f"{n:<12} word/noise {word.sum((1, 2)).mean() / noise.sum((1, 2)).mean():.2f}  gripper share of "
                   f"word effect {word[..., 7].sum() / word.sum():.2f}  s(own) {s[keep, 0].mean():.3f}  s(other) "
                   f"{s[keep, 1].mean():.3f}  residual {np.median(r[keep]):.2f}  by offset "
                   + " ".join(f"{o}:{ds[n][fr['offset'][keep] == o].mean():+.3f}" for o in PROBE_OFFSETS))
    out.append("")
    c = {n: ci(v) for n, v in ds.items()}
    out += [f"CI D_s {n:<12} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for n, v in c.items()]
    need = {"b0", "t3_look_h", "t3_lookc"}
    if not need <= c.keys():
        out.append(f"missing anchors {sorted(need - c.keys())}: no verdict")
        return _write(out)
    floor = max(c["b0"][2], c["t3_look_h"][2])
    hinge_void = c["t3_lookc"][0] <= floor
    out.append(f"floor (max CI upper of b0, t3_look_h) {floor:+.3f}; hinge D_s {c['t3_lookc'][0]:+.3f}"
               + ("  -> hinge shows no arm-only word effect at the look pose: second condition void" if hinge_void
                  else f"; half of it {0.5 * c['t3_lookc'][0]:+.3f}"))
    for n in sorted(k for k in c if k.startswith("t3_pref")):
        ok = c[n][1] > floor and (hinge_void or c[n][0] >= 0.5 * c["t3_lookc"][0])
        out.append(f"S1 {n}: {'PASS' if ok else 'KILL'}")
    return _write(out)


def s2(arm: str = "t3_pref") -> str:
    from dagger.analyze import load
    from dagger.significance import latest_runs, paired_test
    runs = latest_runs(REPO / "dagger/work/runs.tsv")
    geo = json.loads((REPO / "dagger/work/diag/geometry_dev.json").read_text())["scenes"]
    rng = np.random.default_rng(0)

    def row(n):
        e, run = load(runs[n]), runs[n]
        single = e[e.outcome.isin(["right", "wrong"])]
        sc = single.index.get_level_values(0).to_numpy()
        u, inv = np.unique(sc, return_inverse=True)
        r_s, n_s = np.bincount(inv, weights=(single.outcome == "right").to_numpy(float)), np.bincount(inv)
        idx = rng.integers(0, len(u), (10000, len(u)))
        acc = r_s.sum() / n_s.sum()
        lo, hi = np.percentile(r_s[idx].sum(1) / n_s[idx].sum(1), [2.5, 97.5])
        reopen, low = [], []
        for (seed, colour), r in e.iterrows():
            z = np.load(run / r.traj_file)
            w = z["qpos"][:, 7] + z["qpos"][:, 8]
            reopen.append(float((w - np.minimum.accumulate(w)).max()) > 0.02)
            if r.outcome == "none":
                g = geo[str(seed)][colour]
                low.append(-float(((z["tcp_pose"][:, :3] - g["p"]) @ np.asarray(g["approach"])).max()) * 100)
        n = {o: int((e.outcome == o).sum()) for o in ("right", "wrong", "both", "none")}
        return e, dict(SR=e.success.mean(), acc=acc, lo=lo, hi=hi, reopen=np.mean(reopen),
                       low=np.median(low) if low else float("nan"),
                       reach=np.mean(np.asarray(low) <= 0) if low else float("nan"), **n)

    names = [n for n in ("b0@home", "t3_look_h", "t3_cf", "t3_lookc", "t3_lookc_ft6k", arm) if n in runs]
    rows = {n: row(n) for n in names}
    out = [f"{'run':<15}{'SR':>6}{'acc':>7}  acc CI           r/w/b/none     reopen  none: lowest cm (median), share "
           "reaching the grasp height"]
    for n, (_, s) in rows.items():
        out.append(f"{n:<15}{s['SR']:>6.3f}{s['acc']:>7.3f}  [{s['lo']:.3f}, {s['hi']:.3f}]  "
                   f"{s['right']}/{s['wrong']}/{s['both']}/{s['none']:<6}{s['reopen']:>7.2f}  {s['low']:+.2f}, "
                   f"{s['reach']:.2f}")
    if arm not in rows or "t3_look_h" not in rows:
        return _write(out + [f"missing {arm} or t3_look_h run: no verdict"], OUT / "s2.txt")
    (e, s), (eh, _) = rows[arm], rows["t3_look_h"]
    idx = e.index.intersection(eh.index)
    d = paired_test((e.loc[idx, "success"].astype(float) - eh.loc[idx, "success"].astype(float)).to_numpy(),
                    np.array([i for i, _ in idx]), 10000, rng)
    v = ("PASS" if s["lo"] > 0.659 and d[1] > 0 and s["none"] <= 45 else "KILL" if s["hi"] <= 0.659 else "WEAK")
    out += ["", f"dSR {arm} - t3_look_h {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] p={d[3]:.4f} (n={len(idx)})",
            f"S2 {arm}: {v}" + ("  (STRONG)" if s["acc"] >= 0.90 and s["SR"] >= 0.655 else "")]
    return _write(out, OUT / "s2.txt")


def _write(out: list[str], path: Path = PROBE / "report.txt") -> str:
    text = "\n".join(out) + "\n"
    path.write_text(text)
    print(text)
    return text


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"pairs": pairs, "frames": frames, "run": lambda: run(sys.argv[2:]), "report": report,
     "s2": lambda: s2(*sys.argv[2:3])}[cmd]()
