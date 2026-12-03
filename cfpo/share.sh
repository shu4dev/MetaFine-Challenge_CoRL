#!/usr/bin/env bash
# Share trained models and pair data through the team's private Hugging Face store (docs/SETUP.md, "Team store"),
# so that evaluation, rollouts and the viewer need no training.
#
#   bash cfpo/share.sh fetch-models [t3|t1|all]   # -> outputs/cfpo/models/<task>_<model>/, checksums verified
#   bash cfpo/share.sh fetch-data   <t3|t1>       # -> data tarball from the store, extracted at the repo root
#   bash cfpo/share.sh export-models              # maintainer: link the merged models into outputs/cfpo/models
#                                                 #   + SHA256SUMS, print the upload command
#   bash cfpo/share.sh export-data  <t3|t1>       # maintainer: build the data tarball (run.sh pack), print the upload
#
# Models are shared merged (as evaluated), not as LoRA adapters: re-merging an adapter on another machine changes a
# few bf16 values (up to ~1e-4), so a re-merged model is close to, but not exactly, the evaluated one.
# Store: HF_MODELS (default cs593-metafine/checkpoints, model repo) and HF_DATA (cs593-metafine/artifacts, dataset
# repo), under cfpo/. Downloading needs `hf auth login` with read access to the cs593-metafine organization.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
HF_MODELS=${HF_MODELS:-cs593-metafine/checkpoints}
HF_DATA=${HF_DATA:-cs593-metafine/artifacts}
HF=$(command -v hf || command -v huggingface-cli) || { echo "hf CLI not found: pip install huggingface_hub" >&2; exit 1; }
# name : the merged model folder on the maintainer's machine (the evaluated checkpoints)
MODELS=(
  "t3_b0:outputs/lora_pi0_toggle_switch_table_s1000/checkpoints/020000/merged_model"   # BC baseline
  "t3_p:outputs/t3_c27@ts2000/checkpoints/010000/merged_model"                        # P, training seed 2000
  "t3_d:outputs/t3_aimpilot_D/checkpoints/002000/merged_model"                        # D (final), training seed 2000
  "t1_b0:outputs/t1_b0/checkpoints/020000/merged_model"                               # BC baseline
  "t1_p:outputs/t1_p/checkpoints/010000/merged_model"                                 # P (final)
)
FILES=(config.json model.safetensors policy_preprocessor.json policy_postprocessor.json
  policy_preprocessor_step_5_normalizer_processor.safetensors policy_postprocessor_step_0_unnormalizer_processor.safetensors)

case ${1:-} in
  fetch-models)
    sel=${2:-all}; pat=$([ "$sel" = all ] && echo "cfpo/models/*" || echo "cfpo/models/${sel}_*")
    "$HF" download "$HF_MODELS" --include "$pat" "cfpo/models/SHA256SUMS" --local-dir outputs
    (cd outputs/cfpo/models && grep -E "  (${sel/all/t[13]})_" SHA256SUMS | sha256sum -c -)
    echo "models in outputs/cfpo/models: $(cd outputs/cfpo/models && ls -d */ | tr -d / | tr '\n' ' ')" ;;
  fetch-data)
    t=${2:?task: t3 or t1}
    "$HF" download "$HF_DATA" --repo-type dataset --include "cfpo/data/${t}_data.tar" --local-dir outputs
    tar -xf "outputs/cfpo/data/${t}_data.tar" && echo "extracted outputs/cfpo/data/${t}_data.tar at the repo root" ;;
  export-models)
    out=outputs/cfpo/models   # the same folder fetch-models fills, so run.sh and the viewer find them here too
    for m in "${MODELS[@]}"; do
      name=${m%%:*} src=${m#*:}
      rm -rf "${out:?}/$name"; mkdir -p "$out/$name"
      for f in "${FILES[@]}"; do ln "$src/$f" "$out/$name/$f"; done   # hard links: no copy
    done
    (cd "$out" && sha256sum */model.safetensors > SHA256SUMS && cat SHA256SUMS)
    echo "upload (needs write access to ${HF_MODELS%%/*}):"
    echo "  $(basename "$HF") upload $HF_MODELS outputs/cfpo/models cfpo/models" ;;
  export-data)
    t=${2:?task: t3 or t1}
    bash cfpo/run.sh "$t" pack
    echo "upload:"
    echo "  $(basename "$HF") upload $HF_DATA outputs/cfpo/$t/${t}_data.tar cfpo/data/${t}_data.tar --repo-type dataset" ;;
  *) sed -n 2,14p "$0"; exit 1 ;;
esac
