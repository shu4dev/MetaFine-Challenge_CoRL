"""Pooled SR with 95% scene-bootstrap CIs under the official score and R2, per arm (for the report's figures).
Same episode flags as rescore.py report (replayed cap failures that reproduce the official outcome are re-scored).

    PYTHONPATH=. python research/work/t1/rescore/r2_ci.py   -> r2_ci.txt
"""
import numpy as np
import pandas as pd

import research.work.t1.rescore.rescore as R

rep = pd.concat([pd.read_json(f, lines=True) for f in sorted(R.W.glob("eps_*.jsonl"))])
rep = rep.drop_duplicates(["run", "episode_id"], keep="last").set_index(["run", "episode_id"])
ok = (rep.latch == rep.rec_grasped) & (~rep.off)
dirs = R.run_dirs()
lines = []
for s, ms in R.ARMS.items():
    for m in ms:
        per = []
        for t in R.S:
            name = f"{m}@{s}{t}"
            if name not in dirs:
                continue
            e = pd.read_csv(dirs[name] / "episodes.csv")
            e = e[e.protocol == "understanding"].copy()
            e["off"] = e.success.astype(bool)
            e["r2"] = e.off.copy()
            for i, r in e.iterrows():
                key = (name, r.episode_id)
                if r.variant == "cap" and key in rep.index and ok.loc[key]:
                    e.at[i, "r2"] = bool(rep.loc[key, "r2"])
            per.append(e.set_index(["seed", "variant"])[["off", "r2"]].astype(float).sort_index())
        if len(per) < 3:
            continue
        ep = sum(per) / len(per)
        scene = ep.index.get_level_values("seed").to_numpy()
        sc, inv = np.unique(scene, return_inverse=True)
        rng = np.random.default_rng(0)
        idx = rng.integers(0, len(sc), size=(10000, len(sc)))
        out = []
        for rule in ("off", "r2"):
            x = ep[rule].to_numpy()
            ssum, cnt = np.bincount(inv, weights=x), np.bincount(inv)
            b = ssum[idx].sum(1) / cnt[idx].sum(1)
            out.append(f"{rule} {x.mean():.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]")
        lines.append(f"{m + '@' + s:22s} " + "   ".join(out))
txt = "\n".join(lines)
(R.W / "r2_ci.txt").write_text(txt + "\n")
print(txt)
