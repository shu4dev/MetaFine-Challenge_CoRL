#!/usr/bin/env bash
# "Look, then choose" on T3 (look/README.md): demos whose expert first holds still above BOTH sliders, where the
# wrist camera sees their colours, and only then goes to the instructed one. Compared with the planner's usual
# straight demos on the same 400 scenes. Run inside tmux, from anywhere:
#
#   bash look/run.sh data                   # look demos + the straight control data (same 400 start states)
#   bash look/run.sh train look|straight    # B0 + fresh LoRA (dagger/run.sh train), evaluated on the dev scenes
#   bash look/run.sh test look|straight     # evaluate on the held-out test scenes (dagger/jobs/test_seeds_200.json)
#   bash look/run.sh probe                  # dagger/probe.py at the look pose: B0, straight, look
#   bash look/run.sh video                  # look, straight and B0 on the same episodes (dagger/video.py)
#   bash look/run.sh all                    # all of the above; finished steps are skipped
#
# The start states are the reset states of the DAgger job scenes that the BC control already made
# (dagger/work/bc; COLLECT_ONLY=1 bash dagger/run.sh bc bc builds them), and the straight demos are that control's
# planner demos, all of them. Neither arm includes the 200 original demos, so the two differ only in how the
# expert moves. Training, evaluation, the run registry (dagger/work/runs.tsv) and the videos are dagger's.
# Overridable: LOOK_CM (8) LOOK_PAUSE (30) PROCS (16) STEPS (4000) CONDA_ENV.
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LWORK=$REPO/look/work
DWORK=$REPO/dagger/work
ORIG=$REPO/demos/CoRL/toggle_switch_table/mixed/lerobot
B0=${B0:-$REPO/outputs/lora_pi0_toggle_switch_table_s1000/checkpoints/020000/merged_model}
DEV_SEEDS=$REPO/eval/seeds/dev/toggle_switch_table_100.json
TEST_SEEDS=$REPO/dagger/jobs/test_seeds_200.json
LOOK_CM=${LOOK_CM:-8}
LOOK_PAUSE=${LOOK_PAUSE:-30}
PROCS=${PROCS:-16}
DAGGER=$REPO/dagger/run.sh

for base in ~/miniconda3 ~/anaconda3 ~/miniforge3; do
  [ -f "$base/etc/profile.d/conda.sh" ] && { source "$base/etc/profile.d/conda.sh"; break; }
done
conda activate "${CONDA_ENV:-cs593}"
cd "$REPO"
mkdir -p "$LWORK/logs"

need() { [ -e "$1" ] || { echo "missing $1${2:+ ($2)}" >&2; exit 1; }; }
model_of() {  # NAME -> its newest finished merge
  local m; m=$(ls -d "$REPO/outputs/$1"/checkpoints/*/merged_model/merged_from.txt 2>/dev/null | sort | tail -1)
  [ -n "$m" ] || { echo "$1 is not trained yet: bash look/run.sh train ${1#t3_}" >&2; exit 1; }
  dirname "$m"
}
have_run() { [ -f "$DWORK/runs.tsv" ] && awk -F'\t' -v n="$1" '$1 == n {f = 1} END {exit !f}' "$DWORK/runs.tsv"; }
arm() { case ${1:-} in look|straight) echo "$1" ;; *) echo "arm: look | straight" >&2; exit 1 ;; esac; }

data_look() {
  local d=$LWORK/look log=$LWORK/logs/data_look.log
  [ -f "$d/dataset/t3_scenes.json" ] && return 0
  need "$DWORK/bc/branches.jsonl" "start states: COLLECT_ONLY=1 bash dagger/run.sh bc bc"
  mkdir -p "$d"
  [ -e "$d/rollouts" ] || ln -s "$DWORK/bc/rollouts" "$d/rollouts"
  [ -e "$d/states" ] || ln -s "$DWORK/bc/states" "$d/states"
  [ -f "$d/branches.jsonl" ] || cp "$DWORK/bc/branches.jsonl" "$d/branches.jsonl"
  echo "== $(date) look demos (look pose $LOOK_CM cm above the sliders, pause $LOOK_PAUSE steps)" | tee -a "$log"
  python dagger/relabel.py "$d" --procs "$PROCS" --videos 4 --expert look.expert:toggle_switch_look \
    --expert-kwargs "{\"look_cm\": $LOOK_CM, \"pause\": $LOOK_PAUSE}" 2>&1 | tee -a "$log" | grep -E "^\[relabel\] "
  [ -f "$d/segments/t3_scenes.json" ] || python dagger/build_dataset.py segments "$d" "$d/segments" 2>&1 \
    | tee -a "$log" | grep -E "^\[(segments|check)\]"
  python dagger/build_dataset.py aggregate "$d/dataset" "$d/segments" --stats-from "$ORIG" 2>&1 \
    | tee -a "$log" | grep -E "^\[check\]"
}

data_straight() {
  local d=$LWORK/straight log=$LWORK/logs/data_straight.log
  [ -f "$d/dataset/t3_scenes.json" ] && return 0
  need "$DWORK/bc/relabel" "the planner's demos from the same start states: COLLECT_ONLY=1 bash dagger/run.sh bc bc"
  mkdir -p "$d"
  [ -e "$d/relabel" ] || ln -s "$DWORK/bc/relabel" "$d/relabel"
  [ -e "$d/states" ] || ln -s "$DWORK/bc/states" "$d/states"
  echo "== $(date) straight demos: every usable planner demo of $DWORK/bc" | tee -a "$log"
  [ -f "$d/segments/t3_scenes.json" ] || python dagger/build_dataset.py segments "$d" "$d/segments" 2>&1 \
    | tee -a "$log" | grep -E "^\[(segments|check)\]"
  python dagger/build_dataset.py aggregate "$d/dataset" "$d/segments" --stats-from "$ORIG" 2>&1 \
    | tee -a "$log" | grep -E "^\[check\]"
}

train() {
  local a; a=$(arm "$1")
  need "$LWORK/$a/dataset/t3_scenes.json" "bash look/run.sh data"
  if ls "$REPO/outputs/t3_$a"/checkpoints/*/merged_model/merged_from.txt >/dev/null 2>&1 && have_run "t3_$a"; then
    return 0
  fi
  bash "$DAGGER" train "t3_$a" "$LWORK/$a/dataset" none
}

test_eval() {
  local a; a=$(arm "$1")
  need "$TEST_SEEDS" "test scenes: python dagger/make_test_seeds.py"
  have_run "t3_$a@test" || EVAL_SET=test TSEED=0 bash "$DAGGER" eval "t3_$a"
}

probe() {
  local out=$LWORK/probe
  [ -f "$out/scenes.npz" ] || python look/scenes.py --seeds "$DEV_SEEDS" "$TEST_SEEDS" --out "$out" \
    --look-cm "$LOOK_CM" 2>&1 | grep -E "^\[look scenes\]|Error"
  python dagger/probe.py extract "b0=$B0:none" "t3_straight=$(model_of t3_straight):none" \
    "t3_look=$(model_of t3_look):none" --seeds "$DEV_SEEDS" "$TEST_SEEDS" --out "$out" 2>&1 | grep -E "^\[probe\]|Error"
  python dagger/probe.py report "$out" 2>&1 | tee "$out/report.txt"
}

video() {
  bash "$DAGGER" video t3_look right,right,wrong,both,none
  bash "$DAGGER" video t3_straight "$DWORK/videos/t3_look/episodes.txt"
  bash "$DAGGER" video b0 "$DWORK/videos/t3_look/episodes.txt"
}

case ${1:-} in
  data) data_look; data_straight ;;
  train) train "${2:-}" ;;
  test) test_eval "${2:-}" ;;
  probe) probe ;;
  video) video ;;
  all)
    data_look; data_straight
    train look; train straight
    test_eval look; test_eval straight
    probe; video
    { python dagger/significance.py --ref t3_straight --arm t3_look --set test --runs "$DWORK/runs.tsv"
      python dagger/significance.py --ref b0 --arm t3_look --arm t3_straight --set test --runs "$DWORK/runs.tsv"
    } 2>&1 | tee "$LWORK/significance_test.txt"
    ;;
  *) sed -n '2,18p' "$0"; exit 1 ;;
esac
