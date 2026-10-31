"""Load a pi0 LoRA checkpoint WITHOUT merging it, i.e. exactly as it was trained.

tools/merge_lora.py adds B @ A * scale into the bf16 base weights, which rounds every element to bf16
(tools/check_merge.py: 45-55 % of a 4000-step update's elements vanish). Training instead runs the bf16
base and adds the LoRA path separately at full precision; load_lora_pi0 rebuilds that: the base model
named in adapter_config.json (for every dagger arm: merged B0) with the adapter injected by peft.
Measured on b1 and dkp r1, the merged model's actions differ from the unmerged ones by about a tenth of
what training changed, in the same direction (dagger/README.md), so the pipeline keeps merging; this
loader is for checks and for adapters whose merge is not available.

    from dagger.lora import load_policy
    policy, pre, post = load_policy("outputs/t3_kp/checkpoints/004000/pretrained_model")

load_policy takes either a LoRA checkpoint folder (adapter_config.json) or a full model folder
(model.safetensors, e.g. merged B0) and returns what utils.eval_common.load_pi0_policy returns.
The preprocessor/postprocessor (normalisation stats, camera renames) come from the given folder.
Environment variable LORA_BASE overrides the base path stored in adapter_config.json (adapters
trained on another machine).
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def is_adapter(path) -> bool:
    return (Path(path) / "adapter_config.json").exists()


def adapter_base(path) -> Path:
    if os.environ.get("LORA_BASE"):
        return Path(os.environ["LORA_BASE"])
    return Path(json.loads((Path(path) / "adapter_config.json").read_text())["base_model_name_or_path"])


def check_policy_dir(path) -> str | None:
    """None if `path` loads as a trained pi0, else the reason. PI0Policy.from_pretrained silently returns an
    untrained model when model.safetensors is missing, so every loader here checks first."""
    p = Path(path)
    if (p / "model.safetensors").exists():
        return None
    if not is_adapter(p):
        return f"{p} has neither model.safetensors nor adapter_config.json"
    if not (p / "adapter_model.safetensors").exists():
        return f"{p} has adapter_config.json but no adapter_model.safetensors"
    base = adapter_base(p)
    if not (base / "model.safetensors").exists():
        return f"base model {base} of the LoRA checkpoint {p} has no model.safetensors (set LORA_BASE?)"
    return None


def load_lora_pi0(policy_path, device: str = "cuda", tokenizer_path: str | None = None):
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi0.modeling_pi0 import PI0Policy
    from peft import PeftModel

    problem = check_policy_dir(policy_path)
    if problem:
        raise FileNotFoundError(problem)
    base = adapter_base(policy_path)
    cfg = PreTrainedConfig.from_pretrained(policy_path)   # the training config (dtype, features)
    cfg.use_peft = False
    cfg.device = device
    policy = PI0Policy.from_pretrained(str(base), config=cfg)
    peft_model = PeftModel.from_pretrained(policy, str(policy_path))   # injects LoRA layers into `policy`
    n_lora = sum(1 for n, _ in policy.named_modules() if n.endswith("lora_A"))
    if not n_lora:
        raise RuntimeError(f"no LoRA layers were injected from {policy_path}")
    del peft_model   # the LoRA layers now live inside `policy`; keeping the wrapper as an attribute would
    #                  register it as a submodule and make policy -> wrapper -> policy a cycle
    policy._t3_lora = {"adapter": str(Path(policy_path).resolve()), "base": str(base), "lora_modules": n_lora}
    policy.to(device)
    policy.eval()

    try:  # as utils.eval_common.load_pi0_policy: repair PaliGemma's tied embed_tokens <-> lm_head
        pg = policy.model.paligemma_with_expert.paligemma
        lm = pg.lm_head
        lm_w = lm.base_layer.weight if hasattr(lm, "base_layer") else lm.weight
        if not torch.equal(lm_w.data, pg.model.language_model.embed_tokens.weight.data):
            pg.model.language_model.embed_tokens.weight = lm_w
    except AttributeError:
        pass

    overrides: dict = {"device_processor": {"device": device}}
    if tokenizer_path:
        overrides["tokenizer_processor"] = {"tokenizer_name": tokenizer_path}
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=str(policy_path),
                                         preprocessor_overrides=overrides,
                                         postprocessor_overrides={"device_processor": {"device": "cpu"}})
    print(f"[lora] {policy_path}: {n_lora} unmerged LoRA modules on base {base}", flush=True)
    return policy, pre, post


def load_policy(policy_path, device: str = "cuda", tokenizer_path: str | None = None):
    """LoRA checkpoint folder -> load_lora_pi0; full model folder -> utils.eval_common.load_pi0_policy."""
    if is_adapter(policy_path):
        return load_lora_pi0(policy_path, device=device, tokenizer_path=tokenizer_path)
    problem = check_policy_dir(policy_path)
    if problem:
        raise FileNotFoundError(problem)
    from utils.eval_common import load_pi0_policy
    return load_pi0_policy(policy_path, device=device, tokenizer_path=tokenizer_path)


if __name__ == "__main__":  # python dagger/lora.py <dir> ...: exit 1 with the reason unless every dir loads
    import sys
    bad = [m for m in (check_policy_dir(a) for a in sys.argv[1:]) if m]
    for m in bad:
        print(m, file=sys.stderr)
    sys.exit(1 if bad else 0)
