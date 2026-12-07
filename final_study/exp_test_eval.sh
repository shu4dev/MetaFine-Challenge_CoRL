#!/usr/bin/env bash
# Last step: evaluate the chosen final models ONCE on the locked test scenes
# (eval/seeds/test/toggle_switch_table_200.json, 200 scenes x 2 colours, ~20 min per model and seed).
# Run it only after every choice (checkpoint, lambda, steps) has been made on the dev scenes.
#
#   MODELS=final_study/test_models.txt bash final_study/exp_test_eval.sh
#   MODELS=... TORCH_SEEDS="0 1 2" bash final_study/exp_test_eval.sh
#
# MODELS: one "NAME DIR" per line (# comments allowed). DIR is a merged model, or a LoRA checkpoint
# folder with pretrained_model/ (merged here if needed). See final_study/test_models.example.txt.
source "$(dirname "$0")/common.sh"
MODELS=${MODELS:?set MODELS to a file of "NAME DIR" lines}
TORCH_SEEDS=${TORCH_SEEDS:-0}
need TEST_SEEDS "run final_study/make_test_seeds.py first"

resolve_model() {  # echo the merged model for DIR, merging a LoRA checkpoint if needed
  local d=$1
  if [ -f "$d/config.json" ] && compgen -G "$d/*.safetensors" > /dev/null; then echo "$d"; return; fi
  if [ -d "$d/pretrained_model" ]; then merge "$d"; echo "$d/merged_model"; return; fi
  [ "$DRY_RUN" = 1 ] && { echo "$d"; return; }
  echo "not a merged model or LoRA checkpoint: $d" >&2
  exit 2
}

while read -r name dir <&3; do
  [[ -z "${name:-}" || "$name" == \#* ]] && continue
  model=$(resolve_model "$dir")   # an assignment, so a failure stops the script (set -e)
  evaluate "$name" "$model" "$TEST_SEEDS" test "$TORCH_SEEDS"
done 3< "$MODELS"
log "test eval done. Tables: python final_study/compare.py --ref <name> --model <name>='$RUNS_ROOT/test/<name>' ..."
