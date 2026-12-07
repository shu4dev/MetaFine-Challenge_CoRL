#!/usr/bin/env bash
# RQ2: smoother motion at equal success. Every arm continues from the same merged 20k baseline of a
# training seed, for the same number of steps (STEPS) with a fresh LoRA, so all arms are step-matched:
#
#   control             original demos, flow loss only                                  (reference)
#   smooth              smooth (one-spline) demos, flow loss only                        DATA lever
#   prior_hinge_stage   original demos + HINGE_LAMBDA * one-sided stage-wise roughness   LOSS lever (new)
#                       prior whose thresholds come from the smooth demos: can a loss carry the
#                       smoothness of better demos without regenerating the training data?
#   prior_hinge_spec_stage  the same hinge on Jaemin's frequency features (Code_Jaemin/motion_features.py,
#                       20-action windows; ctx_prior.spectral_features), HINGE_SPEC_LAMBDA matched to the
#                       hinge arm's pull (match_lambda.py). T4 only so far
#   prior_stage         original demos + PRIOR_LAMBDA * GMM prior conditioned on stage   (abstract's prior)
#   prior_stage_instr   ... conditioned on stage and colour word; seeds in INSTR_SEEDS only (expected null:
#                       the colour word adds nothing to the motion statistics, fit report -1.15 nats)
#   prior_none          ... context-free GMM (= midterm prior); not in the default ARMS
#   mix_hinge           original + smooth demos in one dataset (DEMOS_MIX, built by demos/merge_datasets.py
#                       when missing) + MIX_LAMBDA * the hinge arm's prior: data and loss levers together.
#                       T3 only (T4 has no smooth demos); not in the default ARMS. Decision rules:
#                       final_study/README.md, "T3 mix" (mix_gate.py)
#
# Each arm is evaluated on the dev scenes (torch seed 0). control and smooth are also evaluated with
# chunk blending (BLEND_K, EXECUTION lever, no training; BLEND_K=0 skips it). Loops run seed by seed.
# Change one thing at a time from the command line, e.g.
#   TRAIN_SEEDS=1000 ARMS="prior_hinge_stage" HINGE_LAMBDA=1e-2 bash final_study/exp_rq2.sh
# Midterm differences: the control now has the same 4000 steps as the smooth arm (it had 2000), and
# the smooth arm is one 4000-step LoRA instead of 2000 + 2000.
source "$(dirname "$0")/common.sh"
if [ "$TASK" = toggle_switch_table ]; then
  ARMS=${ARMS:-"control smooth prior_hinge_stage prior_stage prior_stage_instr"}
else  # T4: no smooth demos. GMM arms dropped 2026-12-03 21:30 (no smoothing on T3; saves ~12 GPU h)
  ARMS=${ARMS:-"control prior_hinge_stage prior_hinge_spec_stage"}
fi
STEPS=${STEPS:-4000}
PRIOR_LAMBDA=${PRIOR_LAMBDA:-1e-3}   # GMM: midterm value, so the context is the only change
# Hinge: from clean to slightly perturbed demo windows the hinge rises by ~0.8, the stage GMM's NLL by
# ~35, so 5e-2 pulls about as hard as the GMM arm at 1e-3 (final_study/README.md, "Lambdas").
# T4 uses the lambda chosen on T3's dev scenes (0.2: approach jerk -29%), not one tuned on T4.
if [ "$TASK" = toggle_switch_table ]; then HINGE_LAMBDA=${HINGE_LAMBDA:-5e-2}; else HINGE_LAMBDA=${HINGE_LAMBDA:-0.2}; fi
# hinge_spec: lambda 0.2 x (rise of the hinge / rise of hinge_spec) on the T4 demos perturbed by
# 0.05 x action std (final_study/priors/t4_orig_hinge_spec_stage.lambda.json: 0.083 / 0.0080 -> 2.1).
# No T3 value: set HINGE_SPEC_LAMBDA by hand there.
if [ "$TASK" = toggle_switch_table ]; then HINGE_SPEC_LAMBDA=${HINGE_SPEC_LAMBDA:-}; else HINGE_SPEC_LAMBDA=${HINGE_SPEC_LAMBDA:-2.1}; fi
# PRIOR_TMAX < 1 applies a prior arm's term only at noise levels t < PRIOR_TMAX (final_study/prior_loss.py);
# the run name then ends in _t<PRIOR_TMAX>. Seed-1000 dev result of the default (every t): the hinge
# term fell 66% in training but the rollouts' approach jerk only 19%.
PRIOR_TMAX=${PRIOR_TMAX:-1}
INSTR_SEEDS=${INSTR_SEEDS:-"1000"}
MIX_LAMBDA=${MIX_LAMBDA:-0.2}   # the hinge arm's T3 test setting (not HINGE_LAMBDA, whose T3 default is the older 5e-2)
BLEND_K=${BLEND_K:-$([ "$TASK" = toggle_switch_table ] && echo 5 || echo 0)}  # T4 evals are long: no blending by default

for seed in $TRAIN_SEEDS; do
  base=$(base_for_seed "$seed")
  for arm in $ARMS; do
    case $arm in
      control)
        name=control_s$seed
        train "$name" "$base" "$DEMOS_ORIG" "$STEPS" "$seed" ;;
      smooth)
        need DEMOS_SMOOTH "LeRobot root of the smooth demos (final_study/demos/make_all.sh smooth)"
        name=smooth_s$seed
        train "$name" "$base" "$DEMOS_SMOOTH" "$STEPS" "$seed" ;;
      mix_hinge)
        if [ ! -d "$DEMOS_MIX" ]; then
          need DEMOS_SMOOTH "smooth demos, half of the mix dataset (final_study/demos/make_all.sh smooth)"
          log "building the mix dataset $DEMOS_MIX"
          run python "$REPO/final_study/demos/merge_datasets.py" "$DEMOS_MIX" "$DEMOS_ORIG" "$DEMOS_SMOOTH"
        fi
        need HINGE_PRIOR "the hinge arm's prior (final_study/fit_ctx_prior.py --head hinge)"
        name=mix_hinge_l${MIX_LAMBDA}_s$seed
        (
          export PRIOR_PATH=$HINGE_PRIOR PRIOR_DATASET_ROOT=$DEMOS_MIX PRIOR_LAMBDA=$MIX_LAMBDA PRIOR_TMAX=1 \
                 PRIOR_LOG=$OUT_ROOT/$name.prior.csv
          train "$name" "$base" "$DEMOS_MIX" "$STEPS" "$seed" python "$REPO/final_study/train_ctx_prior.py"
        ) ;;
      prior_stage_instr | prior_none | prior_stage | prior_hinge_stage | prior_hinge_spec_stage)
        if [ "$arm" = prior_stage_instr ] && [[ " $INSTR_SEEDS " != *" $seed "* ]]; then continue; fi
        ensure_priors
        if [ "$arm" = prior_hinge_stage ]; then
          ppath=$HINGE_PRIOR lam=$HINGE_LAMBDA
        elif [ "$arm" = prior_hinge_spec_stage ]; then
          [ -n "$HINGE_SPEC_LAMBDA" ] || { echo "set HINGE_SPEC_LAMBDA (match_lambda.py)" >&2; exit 2; }
          ppath=$HINGE_SPEC_PRIOR lam=$HINGE_SPEC_LAMBDA
        else
          ppath=$PRIOR_DIR/${TAG}_orig_${arm#prior_}.npz lam=$PRIOR_LAMBDA
        fi
        tsuf=""
        [ "$PRIOR_TMAX" != 1 ] && tsuf=_t$PRIOR_TMAX
        name=${arm}_l${lam}${tsuf}_s$seed
        (
          export PRIOR_PATH=$ppath PRIOR_DATASET_ROOT=$DEMOS_ORIG PRIOR_LAMBDA=$lam PRIOR_TMAX \
                 PRIOR_LOG=$OUT_ROOT/$name.prior.csv
          train "$name" "$base" "$DEMOS_ORIG" "$STEPS" "$seed" python "$REPO/final_study/train_ctx_prior.py"
        ) ;;
      *) echo "unknown arm $arm" >&2; exit 2 ;;
    esac
    evaluate "$name" "$(merged "$name" "$STEPS")" "$DEV_SEEDS" dev 0
    if [ "$BLEND_K" != 0 ] && { [ "$arm" = control ] || [ "$arm" = smooth ]; }; then
      evaluate "blend${BLEND_K}_$name" "$(merged "$name" "$STEPS")" "$DEV_SEEDS" dev 0 --blend "$BLEND_K"
    fi
    release "$name" "$STEPS"
  done
done
log "RQ2 done. Compare: python final_study/compare.py --ref control --model control='$RUNS_ROOT/dev/control_s*' --model blend${BLEND_K}_control='$RUNS_ROOT/dev/blend${BLEND_K}_control_s*' ..."
