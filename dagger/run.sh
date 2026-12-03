#!/usr/bin/env bash
# DAgger x observation-hint experiments on T3 (dagger/README.md). Run inside tmux, from anywhere:
#
#   bash dagger/run.sh b0-train                 # B0 = tools/t3_lora_baseline.sh (20k LoRA, merge, eval)
#   bash dagger/run.sh b0-merge <folder>        #   or B0 from a 20k checkpoint folder (adapter or merged), eval
#   bash dagger/run.sh prepare                  # scene table of the 200 original demos (once)
#   bash dagger/run.sh p1                       # feasibility: expert from B0's states, 20 jobs, stats only
#   bash dagger/run.sh base b1|kp|crop          # no DAgger: B0 + fresh LoRA on the original demos
#   bash dagger/run.sh round ARM 1|2            # DAgger round: rollouts, expert labels, train, eval
#   bash dagger/run.sh collect ARM 1|2          # the same without training (waits for its rollout policy),
#                                               #   to run beside other trainings; round then trains only
#   bash dagger/run.sh bc bc|bckp|bccrop        # equal-budget BC control: fresh expert demos, no DAgger
#                                               #   (COLLECT_ONLY=1: only build the shared BC data)
#   bash dagger/run.sh train NAME DATASET [HINT] # B0 + fresh LoRA on any built dataset, then evaluate (look/run.sh)
#   bash dagger/run.sh eval NAME                # evaluate outputs/NAME (or b0) again (e.g. t3_kp, t3_dkp_r1)
#   bash dagger/run.sh verify                   # is the official SR better than B0? held-out test scenes,
#                                               #   training-seed replicates, dagger/significance.py
#   bash dagger/run.sh probe                    # where is red/blue lost: vision -> Gemma -> actions
#   bash dagger/run.sh video NAME [PICK|FILE]   # engineering videos of NAME's evaluated episodes (replayed):
#                                               #   PICK = outcomes (default right,right,wrong,both,none) or
#                                               #   another video folder's episodes.txt for the same scenes
#   bash dagger/run.sh compare                  # table of the latest eval of every name (reference = B0)
#   bash dagger/run.sh diag                     # dagger/diagnose.py on every eval and branch dir -> $WORK/diag
#
# Arms: b1 = more training only (control), kp / crop = hint only, d = DAgger only, dkp / dcrop = both.
# DAgger arms d, dkp, dcrop use the round-1 recipe, which has two flaws: the expert re-opens a gripper
# the policy already closed (relabel.py --keep-gripper) and the aggregate's normalisation stats replace
# B0's (build_dataset.py aggregate --stats-from). df, dkpf, dcropf are the same arms with both fixed;
# their round 1 relabels the round-1 branch states of d / dkp / dcrop (same rollout policies).
# bc, bckp, bccrop: the behaviour-cloning control for DAgger with the same expert budget. The planner
# demonstrates from the reset states of the DAgger job scenes (dagger/jobs/r1.txt + r2.txt), and a random
# subset is kept until it has as many frames as df's round-1 expert segments (BC_FRAMES overrides);
# trained on the original demos + these, with the original normalisation stats, like df / dkpf / dcropf.
# Every model is a fresh LoRA on top of B0 (merged), trained $STEPS steps on its dataset, merged into
# bf16 weights and evaluated on the 100 dev scenes x red/blue (Understanding, replan every 25, torch
# seed 0). Merging rounds away many small weight updates (tools/check_merge.py) but barely changes the
# actions (dagger/README.md); dagger/lora.py loads a LoRA checkpoint unmerged if ever needed.
# Logs: $WORK/logs/. Overridable environment variables: B0 STEPS SAVE_FREQ RUN_TAG CROP PROCS PER_EPISODE LIMIT CONDA_ENV
# WORK, EVAL_ARGS (extra tools/run_eval.py arguments, e.g. "--n-seeds 20" for a quick look), and
#   TRAIN_SEED  training seed of base / bc / round 1 (default 1000); others are named NAME@ts<seed>
#   EVAL_SET    dev (default) | test: the held-out scenes of dagger/make_test_seeds.py, runs named NAME@test
#               | test2: the fresh held-out set of research iter-017 (dagger/jobs/test2_seeds_200.json), NAME@test2
#   TSEED       torch seed of an evaluation (default 0); others are named NAME[@test]@s<seed>
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=${WORK:-$REPO/dagger/work}
B0=${B0:-$REPO/outputs/lora_pi0_toggle_switch_table_s1000/checkpoints/020000/merged_model}
ORIG=$REPO/demos/CoRL/toggle_switch_table/mixed/lerobot
DEV_SEEDS=$REPO/eval/seeds/dev/toggle_switch_table_100.json
TEST_SEEDS=$REPO/dagger/jobs/test_seeds_200.json
TRAIN_SEED=${TRAIN_SEED:-1000}
EVAL_SET=${EVAL_SET:-dev}
TSEED=${TSEED:-0}
case $EVAL_SET in dev) SEEDS_FILE=$DEV_SEEDS ;; test) SEEDS_FILE=$TEST_SEEDS ;;
  test2) SEEDS_FILE=$REPO/dagger/jobs/test2_seeds_200.json ;;
  test3) SEEDS_FILE=$REPO/dagger/jobs/test3_seeds_200.json ;;   # research iter-021's held-out set, NAME@test3
  *) echo "EVAL_SET must be dev, test, test2 or test3" >&2; exit 1 ;; esac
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
  case $1 in kp|dkp|dkpf|bckp) echo keypoint ;; crop|dcrop|dcropf|bccrop) echo crop ;;
    b1|d|df|bc|look|straight) echo none ;;
    *) echo "unknown arm $1" >&2; return 1 ;; esac
}
KEEP_GRIP='' ORIG_STATS='' SHARE=''
arm_opts() {  # DAgger arm -> KEEP_GRIP, ORIG_STATS (the round-1 fixes), SHARE (arm whose round-1 rollouts to reuse)
  case $1 in
    d|dkp|dcrop) KEEP_GRIP='' ORIG_STATS='' SHARE='' ;;
    df|dkpf|dcropf) KEEP_GRIP=1 ORIG_STATS=1 SHARE=${1%f} ;;
    *) echo "unknown DAgger arm $1" >&2; return 1 ;;
  esac
}
model_of() {  # NAME -> its newest finished merge, else where $STEPS steps will put it
  local m; m=$(ls -d "$REPO/outputs/$1"/checkpoints/*/merged_model/merged_from.txt 2>/dev/null | sort | tail -1)
  if [ -n "$m" ]; then dirname "$m"; else echo "$REPO/outputs/$1/checkpoints/$(printf %06d "$STEPS")/merged_model"; fi
}
arm_of() { local a=${1#t3_}; a=${a%%@*}; echo "${a%_r[0-9]*}"; }   # t3_dkp_r1, t3_bckp@ts2000 -> dkp, bckp
hint_for() {  # NAME -> the hint it was trained with (outputs/NAME/t3_hint.json, written by dagger/train.py), else by arm
  local h
  h=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['hint'])" "$REPO/outputs/$1/t3_hint.json" \
      2>/dev/null) || h=''
  if [ -n "$h" ]; then echo "$h"; else hint_of "$(arm_of "$1")"; fi
}
tsuffix() { if [ "$TRAIN_SEED" != 1000 ]; then echo "@ts$TRAIN_SEED"; fi; }
run_name() {  # NAME -> the name its evaluation is recorded under (eval set and torch seed)
  local n=$1
  if [ "$EVAL_SET" != dev ]; then n=$n@$EVAL_SET; fi
  if [ "$TSEED" != 0 ]; then n=$n@s$TSEED; fi
  echo "$n${RUN_TAG:+@$RUN_TAG}"  # RUN_TAG: e.g. home (re-evaluated on homeserver), swap100 (EVAL_ARGS=--swap-word-at 100)
}
have_run() { [ -f "$WORK/runs.tsv" ] && awk -F'\t' -v n="$1" '$1 == n {f = 1} END {exit !f}' "$WORK/runs.tsv"; }
need() { [ -e "$1" ] || { echo "missing $1${2:+ ($2)}" >&2; exit 1; }; }
# PI0Policy.from_pretrained silently returns an untrained model for a folder without model.safetensors.
# need_full: a full model (B0, the base every arm trains from). need_policy: full model or LoRA checkpoint
# whose base exists (dagger/lora.py loads it unmerged).
need_full() { need "$1/model.safetensors" "${2:-} - needs a merged model, not a LoRA adapter folder"; }
need_policy() { python dagger/lora.py "$1" || { echo "  (${2:-policy})" >&2; exit 1; }; }
latest_runs() {  # name=run dir of the latest evaluation of every name in runs.tsv, in order of first appearance
  awk -F'\t' '{if (!($1 in r)) o[++n] = $1; r[$1] = $2} END {for (i = 1; i <= n; i++) print o[i] "=" r[o[i]]}' \
    "$WORK/runs.tsv"
}
record_run() {  # NAME LOG: the last run folder printed into LOG
  local run; run=$(grep -o "run folder: .*" "$2" | tail -1 | cut -d' ' -f3)
  if [ -n "$run" ]; then printf '%s\t%s\n' "$1" "$run" >> "$WORK/runs.tsv"; fi
}

# evaluate NAME POLICY HINT NOTE (on $EVAL_SET with torch seed $TSEED, recorded as run_name NAME)
evaluate() {
  local name; name=$(run_name "$1")
  local log=$WORK/logs/$name.log flags=()
  need_policy "$2" "evaluated policy"
  need "$SEEDS_FILE" "test scenes: python dagger/make_test_seeds.py"
  if [ "$3" != none ]; then flags=(--t3-hint "$3" --t3-crop "$CROP"); fi
  echo "== $(date) evaluating $name" | tee -a "$log"
  python tools/run_eval.py --task toggle_switch_table --policy-path "$2" "${flags[@]}" \
    --seeds "$SEEDS_FILE" --mode understanding --torch-seed "$TSEED" --n-action-steps 25 \
    --note "$4 [$EVAL_SET scenes, torch seed $TSEED]" ${EVAL_ARGS:-} \
    2>&1 | tee -a "$log" | grep -E "SR=|confusion|run folder"
  record_run "$name" "$log"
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
      --output_dir="$out" --job_name="$name" --steps="$STEPS" --batch_size=4 --num_workers=8 --seed="$TRAIN_SEED" \
      --save_freq="${SAVE_FREQ:-$STEPS}" --log_freq=100 --policy.push_to_hub=false --policy.device=cuda \
      --policy.gradient_checkpointing=true --policy.dtype=bfloat16 --policy.train_expert_only=false \
      --policy.optimizer_lr=1e-4 --policy.scheduler_decay_lr=1e-5 \
      --peft.method_type=LORA --peft.r=16 --peft.target_modules=all-linear \
      '--rename_map={"observation.images.base_camera":"observation.images.base_0_rgb","observation.images.hand_camera":"observation.images.left_wrist_0_rgb"}' \
      >> "$log" 2>&1
  fi
  if [ ! -f "$ck/merged_model/merged_from.txt" ]; then  # merge_lora writes it last: no file = unfinished merge
    rm -rf "$ck/merged_model"
    CUDA_VISIBLE_DEVICES= python tools/merge_lora.py "$ck/pretrained_model" "$ck/merged_model" >> "$log" 2>&1
  fi
  evaluate "$name" "$ck/merged_model" "$hint" \
    "$name: B0 + LoRA $STEPS steps on $data, hint $hint (crop $CROP)"
}

# collect ARM ROUND POLICY HINT: rollouts -> branches -> expert labels -> segments dataset
collect() {
  local arm=$1 round=$2 policy=$3 hint=$4 d=$WORK/$1/r$2 log=$WORK/logs/collect_$1_r$2.log
  need_policy "$policy" "rollout policy"
  mkdir -p "$d"
  if [ "$round" = 1 ] && [ -n "$SHARE" ] && [ ! -e "$d/rollouts" ]; then  # same states as the unfixed arm
    local src=$WORK/$SHARE/r1
    need "$src/branches.jsonl" "round-1 branches of $SHARE: bash dagger/run.sh collect $SHARE 1"
    ln -s "$src/rollouts" "$d/rollouts"
    ln -s "$src/states" "$d/states"
    cp "$src/branches.jsonl" "$d/branches.jsonl"
    echo "== $(date) reusing the round-1 rollouts and branch states of $SHARE ($src)" | tee -a "$log"
  fi
  if [ ! -L "$d/rollouts" ]; then
    echo "== $(date) rollouts of $policy" | tee -a "$log"
    python dagger/rollout.py --policy-path "$policy" --jobs "$REPO/dagger/jobs/r$round.txt" --out "$d/rollouts" \
      --hint "$hint" --crop "$CROP" --n-action-steps 25 ${LIMIT:+--limit "$LIMIT"} \
      2>&1 | tee -a "$log" | grep -E "^\[rollout\]"
  fi
  [ -f "$d/branches.jsonl" ] || python dagger/branches.py "$d/rollouts" "$d" --per-episode "$PER_EPISODE" \
    2>&1 | tee -a "$log"
  echo "== $(date) expert labels ($PROCS processes, keep gripper: ${KEEP_GRIP:-no})" | tee -a "$log"
  python dagger/relabel.py "$d" --procs "$PROCS" --videos "${VIDEOS:-6}" ${KEEP_GRIP:+--keep-gripper} \
    2>&1 | tee -a "$log" | grep -E "^\[relabel\] "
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
    train_eval "t3_$arm$(tsuffix)" "$ORIG" "$WORK/mixed_scenes.json" "$hint"
    ;;
  round|collect)  # collect = everything but training, to run beside another arm's training
    arm=${2:?arm: d | dkp | dcrop | df | dkpf | dcropf}; round=${3:?round: 1 | 2}; hint=$(hint_of "$arm")
    arm_opts "$arm"
    if [ "$round" != 1 ] && [ "$TRAIN_SEED" != 1000 ]; then
      echo "TRAIN_SEED replicates are for round 1 (they share its data); round $round would need its own rollouts" >&2
      exit 1
    fi
    need "$WORK/mixed_scenes.json" "run: bash dagger/run.sh prepare"
    if [ "$round" = 1 ]; then  # round 1 rolls out the arm's no-DAgger model
      case $arm in d|df) pname='' ;; dkp|dkpf) pname=t3_kp ;; dcrop|dcropf) pname=t3_crop ;; esac
    else
      pname=t3_${arm}_r$((round - 1))
    fi
    if [ -n "$pname" ] && [ ! -f "$(model_of "$pname")/merged_from.txt" ]; then
      [ "$1" = collect ] || { echo "$pname is not trained and merged yet" >&2; exit 1; }
      echo "== $(date) waiting for $pname to be trained and merged"
      until [ -f "$(model_of "$pname")/merged_from.txt" ]; do sleep 60; done   # merge_lora writes it last
    fi
    if [ -n "$pname" ]; then policy=$(model_of "$pname"); else policy=$B0; fi
    data=$WORK/$arm/r$round/dataset
    mkdir -p "$WORK/$arm"
    (  # one collector per arm/round: a round started meanwhile waits here, then finds the data done
      flock 9
      if [ ! -f "$data/t3_scenes.json" ]; then
        collect "$arm" "$round" "$policy" "$hint"
        parts=("$ORIG:$WORK/mixed_scenes.json")
        for r in $(seq 1 "$round"); do need "$WORK/$arm/r$r/segments/t3_scenes.json"; parts+=("$WORK/$arm/r$r/segments"); done
        stats=(); if [ -n "$ORIG_STATS" ]; then stats=(--stats-from "$ORIG"); fi
        python dagger/build_dataset.py aggregate "$data" "${parts[@]}" "${stats[@]}" 2>&1 \
          | tee -a "$WORK/logs/collect_${arm}_r$round.log" | grep -E "^\[check\]"
      fi
    ) 9>"$WORK/$arm/r$round.lock"
    if [ "$1" = round ]; then train_eval "t3_${arm}_r$round$(tsuffix)" "$data" "$data/t3_scenes.json" "$hint"; fi
    ;;
  bc)
    arm=${2:?arm: bc | bckp | bccrop}; hint=$(hint_of "$arm")
    case $arm in bc|bckp|bccrop) ;; *) echo "unknown BC arm $arm" >&2; exit 1 ;; esac
    need "$WORK/mixed_scenes.json" "run: bash dagger/run.sh prepare"
    d=$WORK/bc; data=$d/dataset; log=$WORK/logs/collect_bc.log
    mkdir -p "$d"
    (  # one builder: the three BC arms share the dataset
      flock 9
      if [ ! -f "$data/t3_scenes.json" ]; then
        if [ -n "${BC_FRAMES:-}" ]; then frames=$BC_FRAMES; else
          need "$WORK/df/r1/segments/meta/info.json" "df's round-1 segments set the BC budget: bash dagger/run.sh collect df 1, or set BC_FRAMES"
          frames=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['total_frames'])" \
            "$WORK/df/r1/segments/meta/info.json")
        fi
        echo "== $(date) reset states of the r1 + r2 job scenes" | tee -a "$log"
        python dagger/rollout.py --reset-only --jobs dagger/jobs/r1.txt dagger/jobs/r2.txt --out "$d/rollouts" \
          2>&1 | tee -a "$log" | grep -E "^\[rollout\] [0-9]"
        [ -f "$d/branches.jsonl" ] || python dagger/branches.py "$d/rollouts" "$d" --reset-only 2>&1 | tee -a "$log"
        echo "== $(date) expert demos ($PROCS processes)" | tee -a "$log"
        python dagger/relabel.py "$d" --procs "$PROCS" --videos "${VIDEOS:-4}" --keep-gripper \
          2>&1 | tee -a "$log" | grep -E "^\[relabel\] "
        [ -f "$d/segments/t3_scenes.json" ] || python dagger/build_dataset.py segments "$d" "$d/segments" \
          --match-frames "$frames" 2>&1 | tee -a "$log" | grep -E "^\[(segments|check)\]"
        python dagger/build_dataset.py aggregate "$data" "$ORIG:$WORK/mixed_scenes.json" "$d/segments" \
          --stats-from "$ORIG" 2>&1 | tee -a "$log" | grep -E "^\[check\]"
      fi
    ) 9>"$d.lock"
    if [ "${COLLECT_ONLY:-0}" = 1 ]; then exit 0; fi   # build the shared BC data beside another training
    train_eval "t3_$arm$(tsuffix)" "$data" "$data/t3_scenes.json" "$hint"
    ;;
  eval)  # evaluate a trained arm (or b0) again, with the arm's hint, on $EVAL_SET with torch seed $TSEED
    name=${2:?name: b0 | t3_b1 | t3_kp | t3_dkp_r1 | t3_bckp@ts2000 | ...}
    if [ "$name" = b0 ]; then
      need_full "$B0" "B0"
      evaluate b0 "$B0" none "b0: Josh's 20k LoRA baseline"
    else
      need "$(model_of "$name")/merged_from.txt" "$name is not trained and merged yet"
      hint=$(hint_for "$name")
      evaluate "$name" "$(model_of "$name")" "$hint" "$name: re-evaluated, hint $hint (crop $CROP)"
    fi
    ;;
  train)
    name=${2:?name, e.g. t3_look}; data=${3:?dataset root with t3_scenes.json}; hint=${4:-none}
    need "$data/t3_scenes.json" "a dataset built by dagger/build_dataset.py"
    data=$(cd "$data" && pwd)
    train_eval "$name$(tsuffix)" "$data" "$data/t3_scenes.json" "$hint"
    ;;
  verify)  # Is the official SR better than Josh's baseline B0? All steps skip what is already done.
    me=$REPO/dagger/run.sh
    if [ ! -f "$TEST_SEEDS" ]; then python dagger/make_test_seeds.py --out "$TEST_SEEDS" 2>&1 | grep -E "^\[test seeds\]|Error"; fi
    for n in b0 t3_bckp t3_b1 t3_dkpf_r2; do      # existing models on the held-out scenes
      have_run "$n@test" || EVAL_SET=test TSEED=0 bash "$me" eval "$n"
    done
    have_run "b0@test@s1" || EVAL_SET=test TSEED=1 bash "$me" eval b0   # B0 is one model: a 2nd noise seed
    for ts in ${VERIFY_TRAIN_SEEDS:-2000 3000}; do  # bckp's training variance: same data, new LoRA seed
      [ -f "$(model_of "t3_bckp@ts$ts")/merged_from.txt" ] || TRAIN_SEED=$ts EVAL_SET=dev TSEED=0 bash "$me" bc bckp
      have_run "t3_bckp@ts$ts@test" || EVAL_SET=test TSEED=0 bash "$me" eval "t3_bckp@ts$ts"
    done
    python dagger/significance.py --ref b0 --arm t3_bckp --arm t3_dkpf_r2 --arm t3_b1 --set test \
      --runs "$WORK/runs.tsv" 2>&1 | tee "$WORK/verify.txt"
    ;;
  video)
    name=${2:?name: b0 | t3_bckp | ...}; sel=${3:-right,right,wrong,both,none}
    run=$(latest_runs | awk -F= -v n="$name" '$1 == n {print $2}')
    [ -n "$run" ] || { echo "no evaluation of $name in $WORK/runs.tsv" >&2; exit 1; }
    if [ -f "$sel" ]; then sel_args=(--episodes "$sel"); else sel_args=(--pick "$sel"); fi
    python dagger/video.py --replay "$run" "${sel_args[@]}" --label "$name" --out "$WORK/videos/$name" 2>&1 \
      | grep -E "^\[video\]|Error"
    ;;
  probe)  # dagger/probe.py on B0 and the main arms (PROBE_MODELS overrides the arms), dev + test scenes
    out=$WORK/probe; mkdir -p "$out"
    seeds=("$DEV_SEEDS"); if [ -f "$TEST_SEEDS" ]; then seeds+=("$TEST_SEEDS"); fi
    models=("b0=$B0:none")
    for n in ${PROBE_MODELS:-t3_b1 t3_kp t3_bckp t3_dkpf_r2}; do
      need "$(model_of "$n")/merged_from.txt" "$n is not trained and merged yet"
      models+=("$n=$(model_of "$n"):$(hint_for "$n")")
    done
    python dagger/probe.py extract "${models[@]}" --seeds "${seeds[@]}" --out "$out" 2>&1 | grep -E "^\[probe\]|Error"
    python dagger/probe.py report "$out" 2>&1 | tee "$out/report.txt"
    ;;
  compare)  # latest evaluation per name, in order of first appearance
    need "$WORK/runs.tsv" "no evals yet"
    mapfile -t latest < <(latest_runs)
    ref=(); rest=()
    for x in "${latest[@]}"; do if [ "${x%%=*}" = b0 ]; then ref=("$x"); else rest+=("$x"); fi; done
    python dagger/analyze.py "${ref[@]}" "${rest[@]}"
    ;;
  diag)
    need "$WORK/runs.tsv" "no evals yet"
    out=$WORK/diag; mkdir -p "$out"
    [ -f "$out/geometry_dev.json" ] || python dagger/diagnose.py geometry --seeds "$DEV_SEEDS" \
      --out "$out/geometry_dev.json" 2>&1 | grep -E "^\[geometry\]"
    mapfile -t latest < <(latest_runs)
    ref=(); grep -q "^b0=" <(printf '%s\n' "${latest[@]}") && ref=(--ref b0)
    python dagger/diagnose.py episodes "${latest[@]}" --geometry "$out/geometry_dev.json" "${ref[@]}" --out "$out" \
      2>&1 | tee "$out/episodes.txt" | grep -v -i warn
    dirs=()
    for b in "$WORK"/*/r[0-9]*; do
      if [ -d "$b/relabel" ]; then dirs+=("$(basename "$(dirname "$b")")_$(basename "$b")=$b"); fi
    done
    if [ -d "$WORK/bc/relabel" ]; then dirs+=("bc=$WORK/bc"); fi
    if [ ${#dirs[@]} -gt 0 ]; then
      python dagger/diagnose.py segments "${dirs[@]}" --out "$out" 2>&1 | tee "$out/segments.txt"
      python dagger/diagnose.py collect "${dirs[@]}" 2>&1 | tee "$out/collect.txt"
    fi
    ;;
  *)
    sed -n '2,15p' "$0"; exit 1 ;;
esac
