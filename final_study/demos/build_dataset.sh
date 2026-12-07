#!/usr/bin/env bash
# Generated planner demos -> LeRobot dataset in the format of demos/CoRL/toggle_switch_table/mixed/lerobot.
# Same steps as gmm_test/smooth_demos/run_smooth_test.sh: replay each trajectory.h5 with RGB rendering and
# joint-delta actions (needs a Vulkan GPU; a laptop GPU is enough), keep the replays that succeed, convert
# (gmm_test/paired/to_lerobot.py) and align the schema (gmm_test/smooth_demos/fix_meta.py).
#
#   bash final_study/demos/build_dataset.sh SRC_DIR OUT_ROOT [PROCS]
#     SRC_DIR   folder of <colour>_<seed>/trajectory.h5 (gen_look.py or gen_smooth.py output)
#     OUT_ROOT  new LeRobot root, e.g. outputs/demos/look_planner/lerobot (replaced if it exists)
# PYTHON overrides the interpreter; KEEP_RGB=1 keeps the 30 MB-per-demo rendered .h5 files.
set -euo pipefail
SRC=$(realpath "$1")
OUT=$(realpath -m "$2")
PROCS=${3:-6}
export PYTHON=${PYTHON:-python}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"

echo "[build] replaying $(ls -d "$SRC"/*/ | wc -l) demos with $PROCS processes"
ls -d "$SRC"/*/ | xargs -P "$PROCS" -I{} sh -c \
  'test -f {}trajectory.rgb.pd_joint_delta_pos.physx_cpu.h5 || $PYTHON utils/replay_trajectory.py --traj-path {}trajectory.h5 -o rgb -c pd_joint_delta_pos -b physx_cpu --save-traj --no-verbose > {}replay.log 2>&1 || true'
DIRS=()
for d in "$SRC"/*/; do
  grep -q "1/1=100" "${d}replay.log" 2>/dev/null && [ -f "${d}trajectory.rgb.pd_joint_delta_pos.physx_cpu.h5" ] && DIRS+=("${d%/}")
done
echo "[build] ${#DIRS[@]} replays succeeded; converting"
[ ${#DIRS[@]} -gt 0 ] || { echo "[build] nothing to convert" >&2; exit 1; }
rm -rf "$OUT"
mkdir -p "$(dirname "$OUT")"
$PYTHON gmm_test/paired/to_lerobot.py "$OUT" "${DIRS[@]}" > "$OUT.convert.log" 2>&1 || { echo "[build] conversion failed, see $OUT.convert.log" >&2; exit 1; }
$PYTHON gmm_test/smooth_demos/fix_meta.py "$OUT"
if [ "${KEEP_RGB:-0}" != 1 ]; then rm -f "$SRC"/*/trajectory.rgb.pd_joint_delta_pos.physx_cpu.h5; fi
echo "[build] done: $OUT"
