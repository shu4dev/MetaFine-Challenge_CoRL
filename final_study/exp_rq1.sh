#!/usr/bin/env bash
# RQ1: replicate the midterm's instruction-following result (right-only 0.29 -> 0.60, Dongheon's
# t3_lookc_ft6k, dh-t3-dagger look/README.md) with a step-matched control. Default chain per training
# seed, each step a fresh LoRA on the previous merge, as in that run:
#
#   <P>_contrast_s<seed>  look-then-press demos + wrong-word contrastive loss (gmm_test/contrast,
#                         lambda 1, margin 0.05), CONTRAST_STEPS from the baseline
#   <P>_final_s<seed>     same demos, flow loss, RECOVER_STEPS from contrast         (midterm final model)
#   <P>_control_s<seed>   same demos, flow loss, CONTRAST_STEPS + RECOVER_STEPS from the baseline
#                         (same steps as contrast + final: the fair comparison for the headline)
#
# LOOK_STEPS > 0 puts a plain look-demo step (<P>_look_s<seed>) before the chain, which then starts
# from it. ORIG_CELL_SEEDS runs the same chain on the ORIGINAL demos (<P>_orig_*), the empty cell of
# {original, look demos} x {no contrastive, contrastive + recovery}; off by default.
#
# ORIG_STATS=1 (default) trains on a hard-linked copy of DEMOS_PAUSE whose meta/stats.json is the
# original demos': lerobot-train replaces the checkpoint's normalisation stats with the training
# dataset's, and the midterm run kept the baseline's (dagger/build_dataset.py --stats-from).
#
# DEMOS_PAUSE defaults to our look-then-press demos (final_study/demos/gen_look.py --style planner,
# 30-step stop at the look pose, 179 demos on the 200 training scenes); the midterm run had 350 look
# demos from 400 DAgger start states. The combined final model is the same recipe on the smooth look demos:
#   PREFIX=final DEMOS_PAUSE=$PWD/outputs/demos/look_smooth/lerobot bash final_study/exp_rq1.sh
source "$(dirname "$0")/common.sh"
need DEMOS_PAUSE "LeRobot root of the look-then-press demos (final_study/demos/make_all.sh look_planner)"
PREFIX=${PREFIX:-rq1}
LOOK_STEPS=${LOOK_STEPS:-0}
CONTRAST_STEPS=${CONTRAST_STEPS:-4000}
RECOVER_STEPS=${RECOVER_STEPS:-6000}
CONTRAST_MARGIN=${CONTRAST_MARGIN:-0.05}
ORIG_CELL_SEEDS=${ORIG_CELL_SEEDS-""}
ORIG_STATS=${ORIG_STATS:-1}
BLEND_K=${BLEND_K:-0}
CONTROL_STEPS=$((CONTRAST_STEPS + RECOVER_STEPS))

with_orig_stats() {  # with_orig_stats ROOT: echo a hard-linked copy of ROOT with the original demos' stats
  local src=${1%/} dst=${1%/}_origstats
  if ! cmp -s "$dst/meta/stats.json" "$DEMOS_ORIG/meta/stats.json" 2>/dev/null; then
    log "normalisation: $dst = $src with $DEMOS_ORIG/meta/stats.json"
    run rm -rf "$dst"
    run cp -al "$src" "$dst"
    run rm -f "$dst/meta/stats.json"
    run cp "$DEMOS_ORIG/meta/stats.json" "$dst/meta/stats.json"
  fi
  echo "$dst"
}

leaf_eval() {  # leaf_eval NAME STEPS: dev eval (+ blended), then drop the merged copy
  local m
  m=$(merged "$1" "$2")
  evaluate "$1" "$m" "$DEV_SEEDS" dev 0
  if [ "$BLEND_K" != 0 ]; then evaluate "blend${BLEND_K}_$1" "$m" "$DEV_SEEDS" dev 0 --blend "$BLEND_K"; fi
  release "$1" "$2"
}

chain() {  # chain PREFIX START_MODEL DATA SEED
  local p=$1 start=$2 data=$3 seed=$4
  (
    export CONTRAST_MARGIN CONTRAST_LAMBDA=1 CONTRAST_LOG=$OUT_ROOT/${p}_contrast_s$seed.csv
    train "${p}_contrast_s$seed" "$start" "$data" "$CONTRAST_STEPS" "$seed" \
      python "$REPO/gmm_test/contrast/train_contrast.py"
  )
  train "${p}_final_s$seed" "$(merged "${p}_contrast_s$seed" "$CONTRAST_STEPS")" "$data" "$RECOVER_STEPS" "$seed"
  train "${p}_control_s$seed" "$start" "$data" "$CONTROL_STEPS" "$seed"
  leaf_eval "${p}_final_s$seed" "$RECOVER_STEPS"
  leaf_eval "${p}_control_s$seed" "$CONTROL_STEPS"
}

data=$DEMOS_PAUSE
orig=$DEMOS_ORIG
if [ "$ORIG_STATS" = 1 ]; then data=$(with_orig_stats "$DEMOS_PAUSE"); fi

for seed in $TRAIN_SEEDS; do
  start=$(base_for_seed "$seed")
  if [ "$LOOK_STEPS" -gt 0 ]; then
    train "${PREFIX}_look_s$seed" "$start" "$data" "$LOOK_STEPS" "$seed"
    evaluate "${PREFIX}_look_s$seed" "$(merged "${PREFIX}_look_s$seed" "$LOOK_STEPS")" "$DEV_SEEDS" dev 0
    start=$(merged "${PREFIX}_look_s$seed" "$LOOK_STEPS")
  fi
  chain "$PREFIX" "$start" "$data" "$seed"
  if [[ " $ORIG_CELL_SEEDS " == *" $seed "* ]]; then
    chain "${PREFIX}_orig" "$(base_for_seed "$seed")" "$orig" "$seed"
  fi
done
log "$PREFIX done. Compare: python final_study/compare.py --ref ${PREFIX}_control --model ${PREFIX}_control='$RUNS_ROOT/dev/${PREFIX}_control_s*' --model ${PREFIX}_final='$RUNS_ROOT/dev/${PREFIX}_final_s*' ..."
