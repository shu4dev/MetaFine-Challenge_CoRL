#!/usr/bin/env bash
# Step 0: how much does one model's score move when only pi0's sampling noise (torch seed) changes?
# Same merged baseline, same 100 dev scenes x 2 colours, torch seeds 0-4 (~10 min each on a 12 GB GPU).
# The spread sets the smallest difference between models we can call real.
#
#   bash final_study/exp_seed_variance.sh                 # baseline seed 1000
#   SEED=1001 TORCH_SEEDS="0 1 2" bash final_study/exp_seed_variance.sh
source "$(dirname "$0")/common.sh"
SEED=${SEED:-1000}
TORCH_SEEDS=${TORCH_SEEDS:-"0 1 2 3 4"}
run python tools/seed_variance.py --policy-path "$(base_for_seed "$SEED")" --seeds "$DEV_SEEDS" \
  --torch-seeds $TORCH_SEEDS --n-action-steps "$N_ACTION_STEPS" --out-dir "$RUNS_ROOT/seed_variance_s$SEED"
