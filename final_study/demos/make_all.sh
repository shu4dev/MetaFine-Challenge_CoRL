#!/usr/bin/env bash
# Build the three demo variants on the 200 training scenes (gmm_test/smooth_demos/jobs200.txt):
#   outputs/demos/smooth/lerobot        one continuous spline (gmm_test/smooth_demos/gen_smooth.py)   -> RQ2 DEMOS_SMOOTH
#   outputs/demos/look_planner/lerobot  stop above the switch, then press, stop-and-go                -> RQ1 DEMOS_PAUSE
#   outputs/demos/look_smooth/lerobot   stop above the switch, then press, splines                    -> combined final model
# About 1-1.5 h per variant on a 16-thread laptop with an RTX 4050.
#   bash final_study/demos/make_all.sh [variant ...]      # default: all three
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
export PYTHON=${PYTHON:-python}
JOBS=${JOBS:-gmm_test/smooth_demos/jobs200.txt}
PROCS=${PROCS:-8}
ROOT=${ROOT:-outputs/demos}
VARIANTS=${*:-smooth look_planner look_smooth}

for v in $VARIANTS; do
  src=$ROOT/$v/src
  mkdir -p "$src"
  echo "[make_all] $(date '+%F %T') $v: generating"
  case $v in
    smooth)       $PYTHON gmm_test/smooth_demos/gen_smooth.py "$JOBS" "$src" --procs "$PROCS" > "$ROOT/$v/gen.log" 2>&1 ;;
    look_planner) $PYTHON final_study/demos/gen_look.py "$JOBS" "$src" --style planner --procs "$PROCS" > "$ROOT/$v/gen.log" 2>&1 ;;
    look_smooth)  $PYTHON final_study/demos/gen_look.py "$JOBS" "$src" --style smooth --procs "$PROCS" > "$ROOT/$v/gen.log" 2>&1 ;;
    *) echo "unknown variant $v" >&2; exit 2 ;;
  esac
  echo "[make_all] $(date '+%F %T') $v: $(ls -d "$src"/*/ 2>/dev/null | wc -l) generated; building"
  bash final_study/demos/build_dataset.sh "$src" "$ROOT/$v/lerobot" "$PROCS"
done
echo "[make_all] $(date '+%F %T') all done"
