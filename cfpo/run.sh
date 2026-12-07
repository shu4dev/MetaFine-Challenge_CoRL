#!/usr/bin/env bash
# Word-following pi0 on MetaFine T3 / T1 / T2: one entry point for every stage (cfpo/README.md).
#
#   bash cfpo/run.sh <t3|t1|t2> <stage> [<stage> ...]
#
#   data     planner pair data (CPU, hours)           -> $WORK/data, compared with cfpo/data/*.json
#   b0       BC baseline (GPU, ~12 h)                  -> outputs/... (path in cfpo/<task>.env)
#   p        BC + flow-matching preference, 10k steps  -> $WORK/p/merged_model
#   d        T3 only: P + aim-correction BC, 2k steps  -> $WORK/d/merged_model
#   ph       P + our stage-wise hinge prior in the same run (final_study/train_cfpo_hinge.py) -> $WORK/ph/merged_model
#   dh       T3 only: D's stage from PH, hinge on                                         -> $WORK/dh/merged_model
#            (DH_FROM=<merged P> starts it from another model instead, e.g. Dongheon's P: the fast DH)
#            (hinge settings: HINGE_PRIOR / HINGE_LAMBDA in cfpo/<task>.env; final_study/README.md "Combined model")
#            (SAVE_FREQ=<n>: also keep a LoRA checkpoint every n steps under <stage>/train/checkpoints; default: the last only)
#   eval     final model and B0 on the held-out scenes, 3 torch seeds -> $WORK/runs.tsv
#   summary  SR / single ok / wrong / both / none table from $WORK/runs.tsv
#   pack     tarball of the training data for a teammate -> $WORK/<task>_data.tar
#   all      b0 p d eval summary (finished stages are skipped)
#
# Environment: WORK (default outputs/cfpo/<task>), SEED (training seed; T3 2000 = the final model),
# CF_ROOT / AIM_ROOT (data folders), MODEL (eval a given merged model instead), PROCS (CPU workers, default 8),
# SMOKE=1 (20 training steps, 4 eval episodes: checks the wiring in minutes, numbers mean nothing).
# A finished stage is skipped; delete its folder under $WORK to run it again.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO"
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH} HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
T=${1:-}; [ -f "cfpo/$T.env" ] || { sed -n 2,20p "$0"; exit 1; }
shift
SMOKE=${SMOKE:-0}
WORK=$(realpath -m "${WORK:-outputs/cfpo/$T$([ "$SMOKE" = 1 ] && echo _smoke)}")
PROCS=${PROCS:-8}
LOG=$WORK/logs
mkdir -p "$LOG"
COMMON=(--dataset.video_backend=pyav --batch_size=4 --num_workers=8 --log_freq=100 --policy.push_to_hub=false
  --policy.device=cuda --policy.gradient_checkpointing=true --policy.dtype=bfloat16 --policy.train_expert_only=false
  --policy.optimizer_lr=1e-4 --policy.scheduler_decay_lr=1e-5
  --peft.method_type=LORA --peft.r=16 --peft.target_modules=all-linear
  '--rename_map={"observation.images.base_camera":"observation.images.base_0_rgb","observation.images.hand_camera":"observation.images.left_wrist_0_rgb"}')

say() { echo "== $(date '+%m-%d %H:%M') [$T] $*"; }
need() { [ -e "$1" ] || { echo "missing $1${2:+: $2}" >&2; exit 1; }; }
compare() {  # regenerated vs shipped pair list
  if cmp -s "$1" "$2"; then say "$1 equals $2"; else
    say "WARNING: $1 differs from $2 (regenerated data); results may differ from the reported ones"; fi
}
pairs_in() {  # ROOT SHIPPED: ROOT/pairs.json (the shipped list unless the data stage wrote one), checked against ROOT
  [ -f "$1/pairs.json" ] || { [ -n "$2" ] || need "$1/pairs.json" "no shipped list for $T: run the data stage"; cp "$2" "$1/pairs.json"; }
  python cfpo/util.py check "$1/pairs.json" "$1" >&2
  echo "$1/pairs.json"
}

source "cfpo/$T.env"
CF_ROOT=$(realpath -m "$CF_ROOT"); AIM_ROOT=$(realpath -m "${AIM_ROOT:-$WORK/data/aim}")
SHARED=outputs/cfpo/models   # models from `bash cfpo/share.sh fetch-models`, used when none was trained here
[ -f "$B0/config.json" ] || [ ! -f "$SHARED/${T}_b0/config.json" ] || B0=$SHARED/${T}_b0

TRAIN_PY=dagger/train.py   # stage_ph / stage_dh: final_study/train_cfpo_hinge.py (CFPO + hinge in one run)

train() {  # NAME FROM STEPS [VAR=value ...]: one look/pref_loss.py run, merged into $WORK/NAME/merged_model
  local name=$1 from=$2 steps=$3; shift 3
  [ "$SMOKE" = 1 ] && { steps=20; set -- "$@" PREF_HELD_AT=20; }   # the gate step must be a held step
  local out=$WORK/$name ck=$WORK/$name/train/checkpoints/$(printf %06d "$steps")
  if [ -f "$out/merged_model/config.json" ]; then say "$name: done ($out/merged_model)"; return; fi
  need "$from/config.json" "train the previous stage first"
  need "$BC_DATA/meta/info.json" "the BC dataset"
  for x in dataset_ctl dataset_cf; do need "$CF_ROOT/$x/meta/info.json" "run the data stage or unpack the data tarball"; done
  local pairs; pairs=$(pairs_in "$CF_ROOT" "$PAIRS_SHIPPED")
  rm -rf "$out"; mkdir -p "$out"
  say "train $name: $steps steps from $from, seed $SEED (log $LOG/$name.log)"
  # PREF_BRANCH + PREF_SUM + PREF_DOSE + PREF_DOSE_BC = the final method: lerobot's BC loss plus the B0-anchored
  # flow-matching DPO term on branch pairs, margins summed over both instructions (look/pref_loss.py header).
  # PREF_HELD_AT / GATE_AT: one held-pair read at the end (logged, does not touch the training random streams);
  # a PREF_HELD_AT list in the stage's variables (T2) replaces the default.
  env T3_PREF="$pairs" PREF_CF_ROOT="$CF_ROOT" PREF_BRANCH=1 PREF_SUM=1 PREF_DOSE=1 PREF_DOSE_BC=1 \
    PREF_HELD_AT="$steps" "$@" PREF_GATE_AT="$steps" PREF_XFER_AT=0 PREF_SAVE_AT="$steps" PREF_LOG="$out/pref.csv" \
    python "$TRAIN_PY" --policy.path="$from" --dataset.repo_id="$BC_REPO" --dataset.root="$BC_DATA" "${COMMON[@]}" \
    --output_dir="$out/train" --job_name="cfpo_${T}_$name" --steps="$steps" --seed="$SEED" --save_freq="${SAVE_FREQ:-$steps}" \
    > "$LOG/$name.log" 2>&1 || { say "$name: training failed, see $LOG/$name.log"; exit 1; }
  [ "$EXACT_LORA" = 1 ] && python cfpo/util.py lora "$out/pref.csv.lora$steps.pt" "$ck"
  CUDA_VISIBLE_DEVICES= python tools/merge_lora.py "$ck/pretrained_model" "$out/merged_model" --base "$from" > "$LOG/$name.merge.log"
  rm -rf "$out/train/checkpoints/$(printf %06d "$steps")/training_state"
  say "$name: merged -> $out/merged_model"
}

stage_b0() {
  if [ -f "$B0/config.json" ] && [ -f "$P_FROM/config.json" ]; then say "b0: done ($B0)"; return; fi
  say "b0: training (log under $LOG)"; b0_train
}

stage_p() { train p "$P_FROM" "$P_STEPS" "${P_ENV[@]}"; }

stage_d() {
  [ -n "$D_STEPS" ] || { say "d: no D stage for $T"; return; }
  for x in dataset_ctl dataset_rej; do need "$AIM_ROOT/$x/meta/info.json" "run the data stage or unpack the data tarball"; done
  local aim; aim=$(pairs_in "$AIM_ROOT" "$AIM_SHIPPED")
  # PREF_AIM_BC=1: BC on the chosen (re-centre, then press) chunks of the aim pairs, 2 per step, beside P's loss.
  train d "$WORK/p/merged_model" "$D_STEPS" "${D_ENV[@]}" PREF_AIM="$aim" PREF_AIM_BC=1 PREF_AIM_HELD_AT="$D_STEPS"
}

hinge_env() {  # NAME: the hinge prior's env vars for train() (same prior / lambda / noise levels as the RQ2 hinge arm)
  need "$HINGE_PRIOR" "fit it with final_study/fit_ctx_prior.py (final_study/README.md, Combined model)"
  [ -n "${HINGE_LAMBDA:-}" ] || { echo "set HINGE_LAMBDA in cfpo/$T.env" >&2; exit 1; }
  echo "PRIOR_PATH=$(realpath "$HINGE_PRIOR") PRIOR_DATASET_ROOT=$(realpath "$BC_DATA") PRIOR_LAMBDA=$HINGE_LAMBDA" \
       "PRIOR_TMAX=${HINGE_TMAX:-1} PRIOR_LOG=$WORK/$1.prior.csv"
}

stage_ph() {
  local TRAIN_PY=final_study/train_cfpo_hinge.py h
  h=$(hinge_env ph) || exit 1
  # shellcheck disable=SC2086  # word-split VAR=value pairs on purpose
  train ph "$P_FROM" "$P_STEPS" "${P_ENV[@]}" $h
}

stage_dh() {
  [ -n "$D_STEPS" ] || { say "dh: no D stage for $T"; return; }
  for x in dataset_ctl dataset_rej; do need "$AIM_ROOT/$x/meta/info.json" "run the data stage or unpack the data tarball"; done
  local TRAIN_PY=final_study/train_cfpo_hinge.py aim h
  aim=$(pairs_in "$AIM_ROOT" "$AIM_SHIPPED"); h=$(hinge_env dh) || exit 1
  # shellcheck disable=SC2086
  train dh "${DH_FROM:-$WORK/ph/merged_model}" "$D_STEPS" "${D_ENV[@]}" PREF_AIM="$aim" PREF_AIM_BC=1 PREF_AIM_HELD_AT="$D_STEPS" $h
}

stage_eval() {
  local final=${MODEL:-$WORK/$FINAL/merged_model} seeds=(0 1 2) extra=()
  [ -n "${MODEL:-}" ] || [ -f "$final/config.json" ] || [ ! -f "$SHARED/${T}_$FINAL/config.json" ] || final=$SHARED/${T}_$FINAL
  [ "$SMOKE" = 1 ] && { seeds=(0); extra=(--n-seeds 2); }
  for m in "final:$final" "b0:$B0"; do
    local name=${m%%:*} path=${m#*:}
    need "$path/config.json" "train it first, or set MODEL"
    for s in "${seeds[@]}"; do
      local n=$name@s$s
      if [ -f "$WORK/runs.tsv" ] && grep -q "^$n	" "$WORK/runs.tsv"; then say "eval $n: done"; continue; fi
      say "eval $n ($path, torch seed $s)"
      python tools/run_eval.py --task "$TASK" --policy-path "$path" --seeds "$TEST_SEEDS" --mode understanding \
        --torch-seed "$s" --n-action-steps 25 --note "cfpo $T $n" "${extra[@]}" > "$LOG/eval_$n.log" 2>&1 ||
        { say "eval $n failed, see $LOG/eval_$n.log"; exit 1; }
      printf '%s\t%s\n' "$n" "$(grep -o 'run folder: .*' "$LOG/eval_$n.log" | tail -1 | cut -d' ' -f3)" >> "$WORK/runs.tsv"
    done
  done
}

stage_summary() { python cfpo/util.py summary "$T" "$WORK/runs.tsv" | tee "$WORK/summary.txt"; }

stage_data() { data_gen; }

stage_pack() {
  local st=$WORK/pack tar=$WORK/${T}_data.tar
  rm -rf "$st"
  while IFS=: read -r src dst; do
    need "$src"; mkdir -p "$st/$(dirname "$dst")"; ln -s "$(realpath -m "$src")" "$st/$dst"
  done < <(pack_list)
  say "pack -> $tar"
  tar -chf "$tar" -C "$st" .
  rm -rf "$st"
  say "done: $(du -h "$tar" | cut -f1). Unpack at the repo root: tar -xf ${T}_data.tar"
}

[ $# -gt 0 ] || { sed -n 2,20p "$0"; exit 1; }
for s in "$@"; do
  case $s in
    all) for x in b0 p d eval summary; do "stage_$x"; done ;;
    data|b0|p|d|ph|dh|eval|summary|pack) "stage_$s" ;;
    *) echo "unknown stage $s" >&2; exit 1 ;;
  esac
done
