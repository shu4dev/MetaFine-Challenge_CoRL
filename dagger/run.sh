#!/usr/bin/env bash
# DAgger x observation-hint experiments on T3 (dagger/README.md). Run inside tmux, from anywhere:
#
#   bash dagger/run.sh b0-train                 # B0 = tools/t3_lora_baseline.sh (20k LoRA, merge, eval)
#   bash dagger/run.sh b0-merge <folder>        #   or B0 from a 20k checkpoint folder (adapter or merged), eval
#   bash dagger/run.sh prepare                  # scene table of the 200 original demos (once)
#   bash dagger/run.sh p1                       # feasibility: expert from B0's states, 20 jobs, stats only
#   bash dagger/run.sh base b1|kp|crop          # no DAgger: B0 + fresh LoRA on the original demos
#   bash dagger/run.sh round d|dkp|dcrop 1|2    # DAgger round: rollouts, expert labels, train, eval
#   bash dagger/run.sh collect d|dkp|dcrop 1|2  # the same without training (waits for its rollout policy),
#                                               #   to run beside other trainings; round then trains only
#   bash dagger/run.sh compare                  # table of every eval so far (reference = B0)
#
# Arms: b1 = more training only (control), kp / crop = hint only, d = DAgger only, dkp / dcrop = both.
# Every model is a fresh LoRA on top of B0 (merged), trained $STEPS steps on its dataset and evaluated
# on the 100 dev scenes x red/blue (Understanding, replan every 25, torch seed 0). Logs: $WORK/logs/.
# Overridable environment variables: B0 STEPS CROP PROCS PER_EPISODE LIMIT CONDA_ENV WORK, and
# EVAL_ARGS (extra tools/run_eval.py arguments, e.g. "--n-seeds 20" for a quick look).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=${WORK:-$REPO/dagger/work}
B0=${B0:-$REPO/outputs/lora_pi0_toggle_switch_table_s1000/checkpoints/020000/merged_model}
ORIG=$REPO/demos/CoRL/toggle_switch_table/mixed/lerobot
DEV_SEEDS=$REPO/eval/seeds/dev/toggle_switch_table_100.json
PI0_REV=26b99b9439acb1e352439e34ee9c67af0d76efa3   # as tools/t3_lora_baseline.sh
STEPS=${STEPS:-4000}
CROP=${CROP:-96}
PROCS=${PROCS:-16}
PER_EPISODE=${PER_EPISODE:-3}

for base in ~/miniconda3 ~/anaconda3 ~/miniforge3; do
  [ -f "$base/etc/profile.d/conda.sh" ] && { source "$base/etc/profile.d/conda.sh"; break; }
done
conda activate "${CONDA_ENV:-cs593}"
cd "$REPO"
mkdir -p "$WORK/logs"

hint_of() {  # arm -> none | keypoint | crop
  case $1 in kp|dkp) echo keypoint ;; crop|dcrop) echo crop ;; b1|d) echo none ;;
    *) echo "unknown arm $1" >&2; return 1 ;; esac
}
model_of() { echo "$REPO/outputs/$1/checkpoints/$(printf %06d "$STEPS")/merged_model"; }
need() { [ -e "$1" ] || { echo "missing $1${2:+ ($2)}" >&2; exit 1; }; }
# A LoRA checkpoint folder has no model.safetensors; PI0Policy.from_pretrained then silently returns an
# untrained model, so every policy used as a start point or for rollouts must be a merged/full one.
need_full() { need "$1/model.safetensors" "${2:-} - needs a merged model, not a LoRA adapter folder"; }
record_run() {  # NAME LOG: the last run folder printed into LOG
  local run; run=$(grep -o "run folder: .*" "$2" | tail -1 | cut -d' ' -f3)
  if [ -n "$run" ]; then printf '%s\t%s\n' "$1" "$run" >> "$WORK/runs.tsv"; fi
}

# evaluate NAME POLICY HINT NOTE
evaluate() {
  local log=$WORK/logs/$1.log flags=()
  if [ "$3" != none ]; then flags=(--t3-hint "$3" --t3-crop "$CROP"); fi
  echo "== $(date) evaluating $1" | tee -a "$log"
  python tools/run_eval.py --task toggle_switch_table --policy-path "$2" "${flags[@]}" \
    --seeds "$DEV_SEEDS" --mode understanding --torch-seed 0 --n-action-steps 25 --note "$4" ${EVAL_ARGS:-} \
    2>&1 | tee -a "$log" | grep -E "SR=|confusion|run folder"
  record_run "$1" "$log"
}

# train_eval NAME DATASET SCENES HINT: fresh LoRA on B0, merge, evaluate
train_eval() {
  local name=$1 data=$2 scenes=$3 hint=$4 out=$REPO/outputs/$1 log=$WORK/logs/$1.log
  local ck=$out/checkpoints/$(printf %06d "$STEPS")
  need_full "$B0" "B0: bash dagger/run.sh b0-train | b0-merge"
  if [ ! -d "$ck/pretrained_model" ]; then
    echo "== $(date) training $name ($hint, $STEPS steps) on $data" | tee -a "$log"
    T3_HINT=$hint T3_SCENES=$scenes T3_CROP=$CROP python dagger/train.py \
      --policy.path="$B0" \
      --dataset.repo_id="$(basename "$data")" --dataset.root="$data" --dataset.video_backend=pyav \
      --output_dir="$out" --job_name="$name" --steps="$STEPS" --batch_size=4 --num_workers=8 --seed=1000 \
      --save_freq="$STEPS" --log_freq=100 --policy.push_to_hub=false --policy.device=cuda \
      --policy.gradient_checkpointing=true --policy.dtype=bfloat16 --policy.train_expert_only=false \
      --policy.optimizer_lr=1e-4 --policy.scheduler_decay_lr=1e-5 \
      --peft.method_type=LORA --peft.r=16 --peft.target_modules=all-linear \
      '--rename_map={"observation.images.base_camera":"observation.images.base_0_rgb","observation.images.hand_camera":"observation.images.left_wrist_0_rgb"}' \
      >> "$log" 2>&1
  fi
  [ -d "$ck/merged_model" ] || CUDA_VISIBLE_DEVICES= python tools/merge_lora.py \
      "$ck/pretrained_model" "$ck/merged_model" >> "$log" 2>&1
  evaluate "$name" "$ck/merged_model" "$hint" \
    "$name: B0 + LoRA $STEPS steps on $data, hint $hint (crop $CROP)"
}

# collect ARM ROUND POLICY HINT: rollouts -> branches -> expert labels -> segments dataset
collect() {
  local arm=$1 round=$2 policy=$3 hint=$4 d=$WORK/$1/r$2 log=$WORK/logs/collect_$1_r$2.log
  need_full "$policy" "rollout policy"
  echo "== $(date) rollouts of $policy" | tee -a "$log"
  python dagger/rollout.py --policy-path "$policy" --jobs "$REPO/dagger/jobs/r$round.txt" --out "$d/rollouts" \
    --hint "$hint" --crop "$CROP" --n-action-steps 25 ${LIMIT:+--limit "$LIMIT"} \
    2>&1 | tee -a "$log" | grep -E "^\[rollout\]"
  [ -f "$d/branches.jsonl" ] || python dagger/branches.py "$d/rollouts" "$d" --per-episode "$PER_EPISODE" \
    2>&1 | tee -a "$log"
  echo "== $(date) expert labels ($PROCS processes)" | tee -a "$log"
  python dagger/relabel.py "$d" --procs "$PROCS" --videos "${VIDEOS:-6}" 2>&1 | tee -a "$log" | grep -E "^\[relabel\] "
  [ "${STOP_AFTER:-}" = relabel ] && return 0
  [ -f "$d/segments/t3_scenes.json" ] || python dagger/build_dataset.py segments "$d" "$d/segments" 2>&1 \
    | tee -a "$log" | grep -E "^\[(segments|check)\]"
}

case ${1:-} in
  b0-train)
    bash tools/t3_lora_baseline.sh 2>&1 | tee -a "$WORK/logs/b0.log"
    record_run b0 "$WORK/logs/b0.log"
    ;;
  b0-merge)  # SRC: the 20k checkpoint's pretrained_model folder (LoRA adapter), or an already merged model
    src=${2:?folder: checkpoints/020000/pretrained_model (adapter) or merged_model}
    ls "$src"/policy_preprocessor*normalizer*.safetensors >/dev/null 2>&1 \
      || { echo "$src has no normalizer stats (policy_preprocessor_*.safetensors): copy the whole folder" >&2; exit 1; }
    if [ ! -d "$B0" ]; then
      if [ -f "$src/adapter_config.json" ]; then
        base=$(python -c "from huggingface_hub import snapshot_download as d; print(d('lerobot/pi0_base', revision='$PI0_REV'))")
        CUDA_VISIBLE_DEVICES= python tools/merge_lora.py "$src" "$B0" --base "$base" 2>&1 | tee -a "$WORK/logs/b0.log"
      else
        need_full "$src" "b0-merge"
        mkdir -p "$(dirname "$B0")" && cp -r "$src" "$B0"
      fi
    fi
    need_full "$B0"
    evaluate b0 "$B0" none "B0: 20k LoRA baseline from $src"
    ;;
  prepare)
    [ -f "$WORK/mixed_scenes.json" ] || python dagger/build_dataset.py orig-scenes "$ORIG" "$WORK/mixed_scenes.json"
    ;;
  p1)
    LIMIT=${LIMIT:-20} STOP_AFTER=relabel collect p1 1 "$B0" none
    ;;
  base)
    arm=${2:?arm: b1 | kp | crop}; hint=$(hint_of "$arm")
    need "$WORK/mixed_scenes.json" "run: bash dagger/run.sh prepare"
    train_eval "t3_$arm" "$ORIG" "$WORK/mixed_scenes.json" "$hint"
    ;;
  round|collect)  # collect = everything but training, to run beside another arm's training
    arm=${2:?arm: d | dkp | dcrop}; round=${3:?round: 1 | 2}; hint=$(hint_of "$arm")
    need "$WORK/mixed_scenes.json" "run: bash dagger/run.sh prepare"
    if [ "$round" = 1 ]; then  # round 1 rolls out the arm's no-DAgger model
      case $arm in d) policy=$B0 ;; dkp) policy=$(model_of t3_kp) ;; dcrop) policy=$(model_of t3_crop) ;; esac
    else
      policy=$(model_of "t3_${arm}_r$((round - 1))")
    fi
    if [ "$1" = collect ] && [ ! -f "$policy/merged_from.txt" ] && [ "$policy" != "$B0" ]; then
      echo "== $(date) waiting for $policy"
      until [ -f "$policy/merged_from.txt" ]; do sleep 60; done   # merge_lora writes it last
    fi
    data=$WORK/$arm/r$round/dataset
    mkdir -p "$WORK/$arm"
    (  # one collector per arm/round: a round started meanwhile waits here, then finds the data done
      flock 9
      if [ ! -f "$data/t3_scenes.json" ]; then
        collect "$arm" "$round" "$policy" "$hint"
        parts=("$ORIG:$WORK/mixed_scenes.json")
        for r in $(seq 1 "$round"); do need "$WORK/$arm/r$r/segments/t3_scenes.json"; parts+=("$WORK/$arm/r$r/segments"); done
        python dagger/build_dataset.py aggregate "$data" "${parts[@]}" 2>&1 \
          | tee -a "$WORK/logs/collect_${arm}_r$round.log" | grep -E "^\[check\]"
      fi
    ) 9>"$WORK/$arm/r$round.lock"
    if [ "$1" = round ]; then train_eval "t3_${arm}_r$round" "$data" "$data/t3_scenes.json" "$hint"; fi
    ;;
  compare)
    need "$WORK/runs.tsv" "no evals yet"
    ref=$(awk -F'\t' '$1 == "b0" {print $1 "=" $2}' "$WORK/runs.tsv" | tail -1)
    python dagger/analyze.py ${ref:+"$ref"} $(awk -F'\t' '$1 != "b0" {print $1 "=" $2}' "$WORK/runs.tsv")
    ;;
  *)
    sed -n '2,15p' "$0"; exit 1 ;;
esac
