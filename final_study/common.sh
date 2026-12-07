#!/usr/bin/env bash
# Shared settings and helpers for the final-study experiments. Sourced by final_study/exp_*.sh.
#
# TASK picks the task: toggle_switch_table (T3, default) or put_blocks_into_boxes (T4). It sets the
# defaults of the demo, seed and output paths below, and the prior file prefix (t3_ / t4_).
# Every variable below can be set from the environment, e.g.
#   BASE_1001=/data/s1001/checkpoints/020000/merged_model DEMOS_SMOOTH=/data/smooth/lerobot \
#   bash final_study/exp_rq2.sh
#   TASK=put_blocks_into_boxes TRAIN_SEEDS=1000 bash final_study/exp_rq2.sh
# DRY_RUN=1 prints the commands without running anything.
#
# Training follows tools/t3_lora_baseline.sh and the midterm scripts: a fresh LoRA (r=16, all linear
# layers) on top of a merged checkpoint, batch 4, bf16, gradient checkpointing, lr 1e-4 -> 1e-5;
# the adapters are then merged on CPU (tools/merge_lora.py) and evaluated with tools/run_eval.py
# (Understanding protocol, replan every 25 actions). Finished steps are skipped, so a stopped script
# can simply be started again.

set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
[ -n "${ENV_SETUP:-}" ] && source "$ENV_SETUP"   # e.g. ENV_SETUP=~/venvs/metafine/env.sh
cd "$REPO"

TASK=${TASK:-toggle_switch_table}
case $TASK in
  toggle_switch_table)   TAG=t3 OUT_DEFAULT=outputs/final RUNS_DEFAULT=runs/final ;;
  put_blocks_into_boxes) TAG=t4 OUT_DEFAULT=outputs/t4    RUNS_DEFAULT=runs/t4 ;;
  *) echo "TASK must be toggle_switch_table or put_blocks_into_boxes, got $TASK" >&2; exit 2 ;;
esac
OUT_ROOT=${OUT_ROOT:-$REPO/$OUT_DEFAULT}          # LoRA checkpoints and merged models
RUNS_ROOT=${RUNS_ROOT:-$RUNS_DEFAULT}             # eval run folders (run_eval --runs-dir)
DEMOS_ORIG=${DEMOS_ORIG:-$REPO/demos/CoRL/$TASK/mixed/lerobot}
# demo variants built by final_study/demos/make_all.sh (copy outputs/demos/ to the GPU machine)
DEMOS_SMOOTH=${DEMOS_SMOOTH:-$REPO/outputs/demos/smooth/lerobot}            # one continuous spline
DEMOS_PAUSE=${DEMOS_PAUSE:-$REPO/outputs/demos/look_planner/lerobot}        # look-then-press, stop-and-go
DEMOS_LOOK_SMOOTH=${DEMOS_LOOK_SMOOTH:-$REPO/outputs/demos/look_smooth/lerobot}  # look-then-press, splines
DEMOS_MIX=${DEMOS_MIX:-$REPO/outputs/demos/mix_smooth/lerobot}  # original + smooth in one dataset (demos/merge_datasets.py)
DEV_SEEDS=${DEV_SEEDS:-$REPO/eval/seeds/dev/${TASK}_100.json}
TEST_SEEDS=${TEST_SEEDS:-$REPO/eval/seeds/test/${TASK}_200.json}
TRAIN_SEEDS=${TRAIN_SEEDS:-"1000 1001 1002"}
N_ACTION_STEPS=${N_ACTION_STEPS:-25}
BATCH_SIZE=${BATCH_SIZE:-4}
NUM_WORKERS=${NUM_WORKERS:-8}
KEEP_MERGED=${KEEP_MERGED:-0}   # 0: delete a leaf model's merged copy (6.6 GB) after its dev eval
PRIOR_DIR=${PRIOR_DIR:-$REPO/final_study/priors}
DRY_RUN=${DRY_RUN:-0}
mkdir -p "$OUT_ROOT"

TRAIN_COMMON=(
  --dataset.video_backend=pyav --log_freq=100
  --policy.push_to_hub=false --policy.device=cuda
  --policy.gradient_checkpointing=true --policy.dtype=bfloat16 --policy.train_expert_only=false
  --policy.optimizer_lr=1e-4 --policy.scheduler_decay_lr=1e-5
  --peft.method_type=LORA --peft.r=16 --peft.target_modules=all-linear
  '--rename_map={"observation.images.base_camera":"observation.images.base_0_rgb","observation.images.hand_camera":"observation.images.left_wrist_0_rgb"}'
)

log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT_ROOT/final_study.log" >&2; }

run() {  # print the command, run it unless DRY_RUN=1
  echo "+ $*" >&2
  [ "$DRY_RUN" = 1 ] || "$@"
}

run_to() {  # run_to LOGFILE CMD...: like run, with the command's output going to LOGFILE
  local logf=$1
  shift
  echo "+ $*  > $logf" >&2
  [ "$DRY_RUN" = 1 ] || "$@" > "$logf" 2>&1
}

need() {  # need VAR "what it is": stop if VAR is empty or (outside dry runs) missing on disk
  local v=${!1:-}
  if [ -z "$v" ]; then echo "set \$$1: $2" >&2; exit 2; fi
  if [ "$DRY_RUN" != 1 ] && [ ! -e "$v" ]; then echo "\$$1=$v does not exist ($2)" >&2; exit 2; fi
}

base_for_seed() {  # merged 20k baseline of one training seed; override with BASE_<seed>
  local var="BASE_$1" def
  if [ "$TASK" = toggle_switch_table ]; then
    def=$REPO/outputs/lora_pi0_toggle_switch_table_s$1/checkpoints/020000/merged_model
  else  # T4 B0: pi0_base + LoRA 20k on the organizer demos (the cfpo kit's b0_train recipe)
    def=$OUT_ROOT/b0_s$1/checkpoints/020000/merged_model
  fi
  echo "${!var:-$def}"
}

ckpt() { echo "$OUT_ROOT/$1/checkpoints/$(printf %06d "$2")"; }   # ckpt NAME STEPS
merged() { echo "$(ckpt "$1" "$2")/merged_model"; }                # merged NAME STEPS

merge() {  # merge CKPT_DIR: fold its LoRA into CKPT_DIR/merged_model (CPU, ~8 GB RAM)
  [ -d "$1/merged_model" ] && return 0
  run env CUDA_VISIBLE_DEVICES= python "$REPO/tools/merge_lora.py" "$1/pretrained_model" "$1/merged_model" >&2
}

# train NAME BASE DATASET_ROOT STEPS SEED [ENTRY...]
#   ENTRY defaults to lerobot-train; the loss variants take the same arguments:
#   python final_study/train_ctx_prior.py | python gmm_test/contrast/train_contrast.py
#   (export their env vars first). Leaves $(merged NAME STEPS).
train() {
  local name=$1 base=$2 data=$3 steps=$4 seed=$5
  shift 5
  local entry=("$@")
  [ ${#entry[@]} -eq 0 ] && entry=(lerobot-train)
  local out=$OUT_ROOT/$name ck
  ck=$(ckpt "$name" "$steps")
  if [ -d "$ck/merged_model" ]; then log "skip $name: merged model exists"; return 0; fi
  if [ ! -d "$ck/pretrained_model" ]; then
    if [ "$DRY_RUN" != 1 ]; then
      [ -d "$base" ] || { echo "base model not found: $base" >&2; exit 2; }
      [ -d "$out" ] && { echo "$out exists but has no step-$steps checkpoint: remove it or resume by hand" >&2; exit 3; }
    fi
    log "train $name  base=$base  data=$data  steps=$steps  seed=$seed  entry=${entry[*]}"
    run_to "$OUT_ROOT/$name.train.log" "${entry[@]}" --policy.path="$base" \
      --dataset.repo_id="${TAG}_$(basename "$(dirname "$data")")" --dataset.root="$data" \
      --output_dir="$out" --job_name="$name" --steps="$steps" --save_freq="$steps" --seed="$seed" \
      --batch_size="$BATCH_SIZE" --num_workers="$NUM_WORKERS" "${TRAIN_COMMON[@]}"
  fi
  merge "$ck"
}

release() {  # release NAME STEPS: drop the merged copy of a leaf model (adapters stay; re-merge on demand)
  [ "$KEEP_MERGED" = 1 ] && return 0
  local m
  m=$(merged "$1" "$2")
  [ -d "$m" ] && run rm -rf "$m"
  return 0
}

# SAPIEN can render on the GPU. Fails after an NVIDIA driver update until the machine is rebooted (trossen,
# 2026-12-04: CUDA training still ran, every env reset failed with 'Failed to find a supported physical device').
# EVAL_RENDER_BACKEND (utils/eval_common.py) picks another renderer, e.g. sapien_cpu on trossen after that update;
# then the GPU check is skipped.
render_ok() {
  [ -n "${EVAL_RENDER_BACKEND:-}" ] && return 0
  python -c 'import sapien; sapien.render.RenderSystem("cuda:0")' > /dev/null 2>&1
}

wait_render() {  # hold an eval until rendering works, instead of failing and leaving a half-made run folder
  [ "$DRY_RUN" = 1 ] && return 0
  render_ok && return 0
  log "GPU rendering unavailable (driver updated, reboot pending?): eval $1 waits"
  until render_ok; do sleep 600; done
  log "GPU rendering back: eval $1 continues"
}

# evaluate NAME MODEL_DIR SEEDS_FILE SPLIT [TORCH_SEEDS] [EXTRA run_eval ARGS...]
#   -> $RUNS_ROOT/SPLIT/NAME/seed<t>/<timestamp>/      e.g. EXTRA = --blend 5
evaluate() {
  local name=$1 model=$2 seeds=$3 split=$4 tseeds=${5:-0} t dir
  shift $(( $# < 5 ? $# : 5 ))
  for t in $tseeds; do
    dir=$RUNS_ROOT/$split/$name/seed$t
    if compgen -G "$REPO/$dir/*/episodes.csv" > /dev/null; then log "skip eval $name ($split, torch seed $t): done"; continue; fi
    wait_render "$name"
    log "eval $name on $split, torch seed $t $*"
    run python "$REPO/tools/run_eval.py" --task "$TASK" --policy-path "$model" --seeds "$seeds" \
      --mode understanding --torch-seed "$t" --n-action-steps "$N_ACTION_STEPS" --runs-dir "$dir" \
      --note "final_study $split: $name, torch seed $t $*" "$@"
  done
}

# Hinge prior of the prior_hinge_stage arm. T3: thresholds from the smooth demos (the smoothness
# reference). T4 has no smooth demos: thresholds from the original demos, so the hinge only penalises
# windows rougher than 90% of the demos' (fit_ctx_prior.py --coverage 0.9).
if [ "$TASK" = toggle_switch_table ]; then HINGE_PRIOR=$PRIOR_DIR/t3_smooth_hinge_stage.npz
else HINGE_PRIOR=$PRIOR_DIR/${TAG}_orig_hinge_stage.npz; fi
HINGE_SPEC_PRIOR=${HINGE_PRIOR/_hinge_stage/_hinge_spec_stage}  # the same, on Jaemin's frequency features

ensure_priors() {  # GMM arms on the original demos; hinge arm as HINGE_PRIOR above
  if [ ! -f "$PRIOR_DIR/${TAG}_orig_stage_instr.npz" ]; then
    log "fitting GMM motion priors on $DEMOS_ORIG"
    run python "$REPO/final_study/fit_ctx_prior.py" --dataset-root "$DEMOS_ORIG" --name "${TAG}_orig" --out-dir "$PRIOR_DIR"
  fi
  if [ ! -f "$HINGE_PRIOR" ]; then
    if [ "$TASK" = toggle_switch_table ]; then
      need DEMOS_SMOOTH "smooth demos, the reference of the hinge prior (final_study/demos/make_all.sh smooth)"
      log "fitting hinge priors on $DEMOS_SMOOTH"
      run python "$REPO/final_study/fit_ctx_prior.py" --head hinge --dataset-root "$DEMOS_SMOOTH" --name t3_smooth \
        --score-dataset "$DEMOS_ORIG" --out-dir "$PRIOR_DIR"
    else
      log "fitting hinge priors on $DEMOS_ORIG"
      run python "$REPO/final_study/fit_ctx_prior.py" --head hinge --dataset-root "$DEMOS_ORIG" --name "${TAG}_orig" \
        --out-dir "$PRIOR_DIR"
    fi
  fi
  if [ ! -f "$HINGE_SPEC_PRIOR" ]; then  # same reference demos as the hinge arm
    if [ "$TASK" = toggle_switch_table ]; then
      need DEMOS_SMOOTH "smooth demos, the reference of the hinge prior (final_study/demos/make_all.sh smooth)"
      run python "$REPO/final_study/fit_ctx_prior.py" --head hinge_spec --dataset-root "$DEMOS_SMOOTH" --name t3_smooth \
        --out-dir "$PRIOR_DIR"
    else
      run python "$REPO/final_study/fit_ctx_prior.py" --head hinge_spec --dataset-root "$DEMOS_ORIG" --name "${TAG}_orig" \
        --out-dir "$PRIOR_DIR"
    fi
  fi
}
