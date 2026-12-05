#!/usr/bin/env python3
"""Keep some module groups of a LoRA adapter, scale them, and zero the rest (plans/weight-space-word-direction.md).

    python tools/edit_lora.py ADAPTER OUT --keep expert --scale 1
    python tools/edit_lora.py ADAPTER OUT --scale 0.5          # all four groups

Groups are tools/check_merge.py:group_of: vision (SigLIP incl. multi_modal_projector), language (language model,
lm_head), expert (gemma_expert), projections (everything else: action_in/out_proj, state_proj, action_time_mlp_*).
Outside --keep every lora_B is zeroed, so the module's update B A * scaling is 0 (the layer stays, peft loads the
same modules); inside --keep lora_B is multiplied by --scale, so the update is scale * B A * scaling. lora_A and every
other file of ADAPTER (configs, processors) are copied unchanged. OUT must not exist.

Prints Table R0 of ADAPTER: per group the module count, the update norm sqrt(sum ||B A * scaling||_F^2) with
scaling = lora_alpha / r (lora_alpha / sqrt(r) under use_rslora), and its share of the total squared norm.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_merge import group_of  # noqa: E402

GROUPS = {"vision": "vision (SigLIP)", "language": "language model", "expert": "action expert",
          "projections": "projections"}
SUFFIXES = (".lora_A.weight", ".lora_B.weight")


def modules(tensors) -> dict:
    """{module: group}; every key must be a lora_A / lora_B weight and every module must have both."""
    bad = [k for k in tensors if not k.endswith(SUFFIXES)]
    assert not bad, f"keys that are not lora_A / lora_B weights: {bad[:5]}"
    mods = {k[: -len(SUFFIXES[0])] for k in tensors}   # both suffixes have the same length
    missing = [m + s for m in mods for s in SUFFIXES if m + s not in tensors]
    assert not missing, f"modules without both lora_A and lora_B: {missing[:5]}"
    out = {m: group_of(m) for m in mods}
    unknown = set(out.values()) - set(GROUPS.values())
    assert not unknown, f"group_of returned groups this script does not know: {unknown}"
    return out


def table(tensors, mods, scaling) -> dict:
    """{group: [modules, squared update norm]}. ||B A||_F^2 = sum((B^T B) * (A A^T)): r x r, no d_out x d_in product."""
    t = {g: [0, 0.0] for g in GROUPS.values()}
    for m, g in mods.items():
        A = tensors[m + ".lora_A.weight"].double()
        B = tensors[m + ".lora_B.weight"].double()
        t[g][0] += 1
        t[g][1] += float(((B.T @ B) * (A @ A.T)).sum()) * scaling ** 2
    return t


def main() -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("adapter", type=Path, help="LoRA folder with adapter_config.json and adapter_model.safetensors")
    p.add_argument("out", type=Path, help="new folder for the edited adapter (must not exist)")
    p.add_argument("--keep", default=",".join(GROUPS), help=f"comma list of {', '.join(GROUPS)} (default: all)")
    p.add_argument("--scale", type=float, default=1.0, help="factor on the kept lora_B")
    args = p.parse_args()
    names = args.keep.split(",")
    if set(names) - set(GROUPS):
        p.error(f"--keep: unknown group(s) {sorted(set(names) - set(GROUPS))}; use {', '.join(GROUPS)}")
    keep = {GROUPS[n] for n in names}

    cfg = json.loads((args.adapter / "adapter_config.json").read_text())
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern") or cfg.get("use_dora"):
        raise SystemExit("rank/alpha patterns or DoRA are not handled")
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scaling = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r

    with safe_open(str(args.adapter / "adapter_model.safetensors"), "pt") as f:
        meta = f.metadata()
        tensors = {k: f.get_tensor(k) for k in f.keys()}
    mods = modules(tensors)
    edited = dict(tensors)
    for m, g in mods.items():
        k = m + ".lora_B.weight"
        edited[k] = tensors[k] * args.scale if g in keep else torch.zeros_like(tensors[k])

    before, after = table(tensors, mods, scaling), table(edited, mods, scaling)
    for g in GROUPS.values():  # self-check: kept groups' squared norms scale by S^2, the others are exactly 0
        want = before[g][1] * args.scale ** 2 if g in keep else 0.0
        assert math.isclose(after[g][1], want, rel_tol=1e-5, abs_tol=0.0), (g, after[g][1], want)

    shutil.copytree(args.adapter, args.out, ignore=shutil.ignore_patterns("adapter_model.safetensors"))
    save_file(edited, str(args.out / "adapter_model.safetensors"), metadata=meta)

    total = sum(sq for _, sq in before.values())
    rows = list(before.items()) + [("ALL", (sum(n for n, _ in before.values()), total))]
    print(f"Table R0: {args.adapter} (r={r}, lora_alpha={alpha}, scaling={scaling:g}, "
          f"rslora={bool(cfg.get('use_rslora'))})")
    print(f"{'group':<16} {'modules':>7} {'update norm':>12} {'share':>7}")
    for g, (n, sq) in rows:
        print(f"{g:<16} {n:>7} {math.sqrt(sq):>12.4f} {sq / total:>7.1%}")
    print(f"kept {', '.join(n for n in GROUPS if GROUPS[n] in keep)} x {args.scale:g}, zeroed the rest -> {args.out}")


if __name__ == "__main__":
    main()
