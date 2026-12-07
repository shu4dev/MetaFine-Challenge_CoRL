#!/usr/bin/env bash
# Share trained models and pair data through the team's private Hugging Face store (docs/SETUP.md, "Team store"),
# so that evaluation, rollouts and the viewer need no training.
#
#   bash cfpo/share.sh fetch-models [t3|t1|t4|all]   # adapters (~170 MB each) -> merged models in outputs/cfpo/models/
#   bash cfpo/share.sh fetch-data   <t3|t1>       # data tarball from the store, extracted at the repo root
#   bash cfpo/share.sh export-models              # maintainer: stage the LoRA adapters, print the upload command
#   bash cfpo/share.sh export-data  <t3|t1>       # maintainer: build the data tarball (run.sh pack), print the upload
#
# Models travel as LoRA adapters (about 2.4 GB for all fourteen) and are merged locally, in order, on top of the public
# lerobot/pi0_base (CPU, about 2 minutes and 16 GB of RAM per merge). bf16 rounding in the merge differs slightly
# between machines, so a locally merged model can differ from the evaluated one by about 1e-4 in a few weights.
# Store: HF_MODELS (default cs593-metafine/checkpoints, model repo) and HF_DATA (cs593-metafine/artifacts, dataset
# repo), under cfpo/. Downloading needs `hf auth login` with read access to the cs593-metafine organization.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
HF_MODELS=${HF_MODELS:-cs593-metafine/checkpoints}
HF_DATA=${HF_DATA:-cs593-metafine/artifacts}
HF=$(command -v hf || command -v huggingface-cli) || { echo "hf CLI not found: pip install huggingface_hub" >&2; exit 1; }
PI0_REV=26b99b9439acb1e352439e34ee9c67af0d76efa3
# name : base (pi0_base or a name listed before it) : the evaluated checkpoint on the maintainer's machine
MODELS=(
  "t3_b0:pi0_base:outputs/lora_pi0_toggle_switch_table_s1000/checkpoints/020000"   # T3 BC baseline
  "t3_p:t3_b0:outputs/t3_c27@ts2000/checkpoints/010000"                            # T3 P, training seed 2000
  "t3_d:t3_p:outputs/t3_aimpilot_D/checkpoints/002000"                             # T3 D155-T3, training seed 2000
  "t3_c38:t3_p:outputs/t3_c38/checkpoints/002000"                                  # T3 D-T3: P + 2k aim BC, 983 chunks
  "t1_b0_10k:pi0_base:outputs/t1_b0/checkpoints/010000"                            # T1 BC at 10k (P's base)
  "t1_b0:pi0_base:outputs/t1_b0/checkpoints/020000"                                # T1 BC baseline
  "t1_p:t1_b0_10k:outputs/t1_p/checkpoints/010000"                                 # T1 P
  "t1_aimd:t1_p:outputs/t1_aimD/checkpoints/002000"                                # T1 D-T1: P + cap aim-correction BC
  "t3_dh:t3_p:outputs/release/t3_dh"                                               # DH-T3 (final): D-T3's recipe + approach hinge (Jaemin)
  "t1_dh:t1_p:outputs/t1_dh/checkpoints/002000"                                    # DH-T1 (final): D-T1's recipe + approach hinge
  "t4_b0_10k:pi0_base:outputs/release/t4_b0_10k"                                   # T4 BC at 10k (P-T4's base; Jaemin)
  "t4_b0:pi0_base:outputs/release/t4_b0"                                           # B0-T4: T4 BC baseline, 20k (Jaemin)
  "t4_p:t4_b0_10k:outputs/release/t4_p"                                            # P-T4: B0-T4 at 10k + 10k BC + CFPO (Jaemin)
  "t4_dh:t4_p:outputs/release/t4_dh"                                               # DH-T4: P-T4 + grasp correction + hinge, all stages (Jaemin; claims failed)
)
FILES=(adapter_model.safetensors config.json policy_preprocessor.json policy_postprocessor.json
  policy_preprocessor_step_5_normalizer_processor.safetensors policy_postprocessor_step_0_unnormalizer_processor.safetensors)
AD=outputs/cfpo/adapters   # downloaded / staged adapters (the store keeps them under cfpo/adapters/)
MD=outputs/cfpo/models     # merged models, used by cfpo/run.sh and cfpo/viewer.py

merge_one() {  # name base: merge AD/name on top of its base into MD/name
  local name=$1 base=$2 b
  [ -f "$MD/$name/config.json" ] && { echo "$name: merged already"; return; }
  if [ "$base" = pi0_base ]; then
    b=$(python -c "from huggingface_hub import snapshot_download as d; print(d('lerobot/pi0_base', revision='$PI0_REV'))")
  else
    b=$REPO/$MD/$base
  fi
  echo "$name: merging on $base"
  CUDA_VISIBLE_DEVICES= python tools/merge_lora.py "$AD/$name" "$MD/$name" --base "$b" > /dev/null
}

case ${1:-} in
  fetch-models)
    sel=${2:-all}
    "$HF" download "$HF_MODELS" --include "cfpo/adapters/*" --local-dir outputs
    (cd "$AD" && sha256sum --quiet -c SHA256SUMS && echo "checksums ok")
    for m in "${MODELS[@]}"; do
      IFS=: read -r name base _ <<< "$m"
      if [ "$sel" = all ] || [ "${name%%_*}" = "$sel" ]; then merge_one "$name" "$base"; fi
    done
    echo "models in $MD: $(cd "$MD" && ls -d */ | tr -d / | tr '\n' ' ')" ;;
  fetch-data)
    t=${2:?task: t3 or t1}
    "$HF" download "$HF_DATA" --repo-type dataset --include "cfpo/data/${t}_data.tar" --local-dir outputs
    tar -xf "outputs/cfpo/data/${t}_data.tar" && echo "extracted outputs/cfpo/data/${t}_data.tar at the repo root" ;;
  export-models)
    rm -rf "$AD"; mkdir -p "$AD"
    for m in "${MODELS[@]}"; do
      IFS=: read -r name base src <<< "$m"
      mkdir -p "$AD/$name"
      for f in "${FILES[@]}"; do ln "$src/pretrained_model/$f" "$AD/$name/$f"; done   # hard links: no copy
      python - "$src/pretrained_model/adapter_config.json" "$AD/$name/adapter_config.json" "$base" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c["base_model_name_or_path"] = sys.argv[3]   # a name, not a local path
json.dump(c, open(sys.argv[2], "w"), indent=2)
PY
    done
    (cd "$AD" && sha256sum */* > SHA256SUMS && echo "staged $(du -sh . | cut -f1) in $AD")
    echo "upload (needs write access to ${HF_MODELS%%/*}):"
    echo "  $(basename "$HF") upload $HF_MODELS $AD cfpo/adapters" ;;
  export-data)
    t=${2:?task: t3 or t1}
    bash cfpo/run.sh "$t" pack
    echo "upload:"
    echo "  $(basename "$HF") upload $HF_DATA outputs/cfpo/$t/${t}_data.tar cfpo/data/${t}_data.tar --repo-type dataset" ;;
  *) sed -n 2,15p "$0"; exit 1 ;;
esac
