"""Small helpers for cfpo/run.sh.

    python cfpo/util.py lora PT CKPT       # put the LoRA saved by look/pref_loss.py (PREF_SAVE_AT) into CKPT/pretrained_model
    python cfpo/util.py check PAIRS ROOT   # the pair list's indices point at episode starts of ROOT's datasets
    python cfpo/util.py summary TASK RUNS  # per-model table from RUNS (name <tab> run folder, one line per evaluation)

Why `lora`: look/pref_loss.py saves the LoRA at the START of step N (the model after N - 1 updates), and that is the
reported model. lerobot's own checkpoint at step N has one update more. The checkpoint folder is kept for its
config, adapter config and processors; only adapter_model.safetensors is replaced.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def lora(pt, ckpt):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    dst = Path(ckpt) / "pretrained_model" / "adapter_model.safetensors"
    out = {"base_model.model." + k.replace(".default", ""): v.contiguous()
           for k, v in torch.load(pt, map_location="cpu").items()}
    with safe_open(str(dst), "pt") as f:
        assert set(out) == set(f.keys()), "LoRA names differ from the checkpoint's"
    save_file(out, str(dst))
    back = load_file(str(dst))
    assert all(torch.equal(back[k], out[k]) for k in out), "read-back differs"
    (Path(ckpt) / "pretrained_model" / "lora_from.txt").write_text(f"{Path(pt).resolve()}\n")
    print(f"[cfpo] {len(out)} LoRA tensors from {pt} -> {dst}")


def check(pairs, root):
    """Every pair index must be the first frame of an episode in ROOT's two datasets (the lists hold global indices,
    so data built or unpacked differently fails here instead of training on the wrong frames)."""
    rec = json.loads(Path(pairs).read_text())
    keys = [k for k in ("branch_train", "branch_held", "aim_train", "aim_held") if rec.get(k)]
    second = "dataset_rej" if keys[0].startswith("aim") else "dataset_cf"
    starts = {}
    for ds in ("dataset_ctl", second):
        t = pd.concat([pd.read_parquet(f, columns=["index", "frame_index"])
                       for f in sorted((Path(root) / ds / "data").rglob("*.parquet"))])
        starts[ds] = set(t["index"][t.frame_index == 0].astype(int))
    bad = [e for k in keys for e in rec[k] if e[0] not in starts["dataset_ctl"] or e[1] not in starts[second]]
    n = sum(len(rec[k]) for k in keys)
    if bad:
        sys.exit(f"[cfpo] {len(bad)} of {n} pairs in {pairs} do not point at episode starts of {root}: "
                 f"the datasets do not match this pair list (first {bad[0]})")
    print(f"[cfpo] {pairs}: {n} pairs match {root}")


def outcomes(task, run_dir):
    e = pd.read_csv(Path(run_dir) / "episodes.csv")
    e = e[e.protocol == "understanding"].copy()
    e["success"] = e.success.astype(str).str.lower().isin(["true", "1"])
    if task == "t3":
        other = e.variant.map({"red": "blue", "blue": "red"})
        got = e.toggled.fillna("none").astype(str)
        e["outcome"] = np.select([got == e.variant, got == other, got == "both"], ["right", "wrong", "both"], "none")
    elif task == "t4":   # cube_in_left: a colour, "none" or "multi:<colours>"; multi counts as wrong (final_study)
        got = e.cube_in_left.fillna("none").astype(str).str.strip().str.lower()
        wrong = got.isin(["red", "blue", "green"]) | got.str.startswith("multi:")
        e["outcome"] = np.where(got == e.variant, "right", np.where(wrong, "wrong", "none"))
    else:
        got = e.grasped_part.fillna("none").astype(str).str.lower()
        e["outcome"] = np.where(got == e.variant, "right", np.where(got.isin(["cap", "body"]), "wrong", "none"))
    return e


def summary(task, runs):
    groups = defaultdict(list)
    for line in Path(runs).read_text().splitlines():
        if line.strip():
            name, d = line.split("\t")[:2]
            groups[name.split("@")[0]].append(d)
    head = f"{'model':<10}{'runs':>5}{'episodes':>9}{'SR':>8}{'single ok':>11}{'wrong':>8}{'both ok':>9}{'none':>8}{'acc':>8}"
    print(head)
    for model, dirs in groups.items():
        e = pd.concat([outcomes(task, d) for d in dirs])
        n, o, s = len(e), e.outcome, e.success
        right, wrong = int((o == "right").sum()), int((o == "wrong").sum())
        print(f"{model:<10}{len(dirs):>5}{n:>9}{s.mean():>8.3f}{((o == 'right') & s).mean():>11.3f}"
              f"{(o == 'wrong').mean():>8.3f}{((o == 'both') & s).mean():>9.3f}{(o == 'none').mean():>8.3f}"
              f"{right / max(right + wrong, 1):>8.3f}")
    print("SR = official success rate. single ok = only the instructed slider / part, and success. both ok = both "
          "sliders moved and counted as success (T3 only); T4 wrong includes several cubes in the left box. acc = right / (right + wrong) among single choices.")


if __name__ == "__main__":
    {"lora": lora, "check": check, "summary": summary}[sys.argv[1]](*sys.argv[2:])
