#!/usr/bin/env python3
"""How much of a LoRA update survives tools/merge_lora.py? Weight-space check, CPU only, no model build.

    python tools/check_merge.py <adapter dir> <merged dir> [--base <base dir>] [--json out.json]

Training runs the base weights in the training dtype (bf16 for most of pi0) and adds the LoRA path
x @ A^T @ B^T * scale separately, at full adapter precision. merge_lora.py instead adds
dW = B @ A * scale into the bf16 weights, so every element is rounded to bf16: updates smaller than
half a bf16 step of their weight vanish, larger ones are rounded. The merged model is what every
evaluation, rollout and the submission use. For every LoRA-targeted weight this compares

    effective update = merged weight - base weight (cast to the merged weight's dtype, as in training)
    intended update  = B @ A * scale   (from the adapter, float32)

and reports, per part of the model: the relative error |eff - dW| / |dW|, the share of nonzero dW
elements that were rounded away entirely, and the update's size relative to the weights.
A relative error near 0 means the merged model is the trained model; near 1 means the update is
mostly lost.

--base defaults to the merged_from.txt / adapter_config.json base. Files are read in row chunks,
so memory stays at a few GB even for lm_head.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

CHUNK = 4096


def group_of(module: str) -> str:
    if "vision_tower" in module or "multi_modal_projector" in module:
        return "vision (SigLIP)"
    if "gemma_expert" in module:
        return "action expert"
    if "language_model" in module or "lm_head" in module:
        return "language model"
    return "projections"


def base_dir_of(adapter: Path, merged: Path) -> Path:
    mf = merged / "merged_from.txt"
    if mf.exists():
        m = re.search(r"^base: (.+)$", mf.read_text(), re.M)
        if m:
            return Path(m.group(1).strip())
    return Path(json.loads((adapter / "adapter_config.json").read_text())["base_model_name_or_path"])


def main() -> None:
    import torch
    from safetensors import safe_open

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("adapter", type=Path, help="checkpoint pretrained_model folder (adapter_model.safetensors)")
    p.add_argument("merged", type=Path, help="merge_lora.py output folder (model.safetensors)")
    p.add_argument("--base", type=Path, default=None)
    p.add_argument("--json", type=Path, default=None, help="also write the per-group numbers here")
    p.add_argument("--worst", type=int, default=8, help="list this many modules with the largest error")
    args = p.parse_args()

    cfg = json.loads((args.adapter / "adapter_config.json").read_text())
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("use_dora"):
        raise SystemExit("rank/alpha patterns or DoRA are not handled")
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r
    base_dir = args.base or base_dir_of(args.adapter, args.merged)
    print(f"[check_merge] adapter {args.adapter}\n[check_merge] merged  {args.merged}\n"
          f"[check_merge] base    {base_dir}\n[check_merge] r={r} alpha={alpha} scale={scale}")

    ad = safe_open(str(args.adapter / "adapter_model.safetensors"), "pt")
    bs = safe_open(str(base_dir / "model.safetensors"), "pt")
    mg = safe_open(str(args.merged / "model.safetensors"), "pt")
    base_keys, merged_keys = set(bs.keys()), set(mg.keys())
    mods = sorted(k[len("base_model.model."):-len(".lora_A.weight")] for k in ad.keys() if k.endswith(".lora_A.weight"))

    acc = defaultdict(lambda: defaultdict(float))
    per_mod, skipped = [], []
    for mod in mods:
        key = f"{mod}.weight"
        bkey = key if key in base_keys else key.removeprefix("model.")   # pi0_base has no "model." prefix
        if key not in merged_keys or bkey not in base_keys:
            skipped.append(key)
            continue
        A = ad.get_tensor(f"base_model.model.{mod}.lora_A.weight").float()
        B = ad.get_tensor(f"base_model.model.{mod}.lora_B.weight").float()
        ms, bsl = mg.get_slice(key), bs.get_slice(bkey)
        rows = ms.get_shape()[0]
        s = defaultdict(float)
        dtype = None
        for r0 in range(0, rows, CHUNK):
            wm = ms[r0:r0 + CHUNK]
            dtype = wm.dtype
            ref = bsl[r0:r0 + CHUNK].to(wm.dtype).float()   # the base weight as training saw it
            eff = wm.float() - ref
            dw = (B[r0:r0 + CHUNK] @ A) * scale
            nz = dw != 0
            s["dw2"] += float((dw * dw).sum())
            s["err2"] += float(((eff - dw) ** 2).sum())
            s["w2"] += float((ref * ref).sum())
            s["nz"] += float(nz.sum())
            s["lost"] += float((nz & (eff == 0)).sum())
        g = group_of(mod)
        for k, v in s.items():
            acc[g][k] += v
            acc["ALL"][k] += v
        acc[g]["n"] += 1
        acc["ALL"]["n"] += 1
        per_mod.append((math.sqrt(s["err2"] / s["dw2"]) if s["dw2"] else 0.0, mod, str(dtype).replace("torch.", "")))

    rows_out = {}
    print(f"\n{'part':<16} {'modules':>7} {'rel. error':>10} {'lost elems':>10} {'|dW|/|W|':>9}")
    for g in sorted(k for k in acc if k != "ALL") + ["ALL"]:
        a = acc[g]
        row = {"modules": int(a["n"]),
               "rel_error": math.sqrt(a["err2"] / a["dw2"]) if a["dw2"] else 0.0,
               "lost_share": a["lost"] / a["nz"] if a["nz"] else 0.0,
               "update_rel_size": math.sqrt(a["dw2"] / a["w2"]) if a["w2"] else 0.0}
        rows_out[g] = row
        print(f"{g:<16} {row['modules']:>7} {row['rel_error']:>10.3f} {row['lost_share']:>9.1%} "
              f"{row['update_rel_size']:>9.2e}")
    print(f"\nworst {args.worst} modules (rel. error, dtype in the merged file):")
    for e, mod, dt in sorted(per_mod, reverse=True)[: args.worst]:
        print(f"  {e:6.3f}  {dt:<8} {mod}")
    if skipped:
        print(f"\n{len(skipped)} LoRA weights not compared (absent from the base or merged file, e.g. tied): "
              + ", ".join(skipped[:5]))
    if args.json:
        args.json.write_text(json.dumps({"adapter": str(args.adapter), "merged": str(args.merged), "base": str(base_dir),
                                         "groups": rows_out, "skipped": skipped}, indent=1) + "\n")


if __name__ == "__main__":
    main()
