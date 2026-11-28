#!/usr/bin/env bash
# Queue replay sampling, then the unchanged occupancy-extension downstream
# chain (input, digitization, theta split, CKF, report) on a replay plan.
set -euo pipefail

for name in CT_DIR REPLAY_ROOT DATASETS GENBIB_DIR GEOMAP IMAGE_V2_11 IMAGE BENCHMARK_DIR; do
  [ -n "${!name:-}" ] || { echo "export $name before queueing" >&2; exit 1; }
done
PLAN="$REPLAY_ROOT/plan.json"; test -f "$PLAN"; mkdir -p "$REPLAY_ROOT/logs"
EVENTS=$(python3 "$CT_DIR/norm42_train_10pct/occupancy_extension/plan_task.py" \
  --plan "$PLAN" --stage event --index 0 --count)
DEPENDENCY_ARGS=()
[ -z "${AFTEROK:-}" ] || DEPENDENCY_ARGS=(--dependency="afterok:$AFTEROK")

SAMPLE=$(sbatch --parsable "${DEPENDENCY_ARGS[@]}" \
  --array="0-$((EVENTS - 1))%${REPLAY_CONCURRENCY:-10}" \
  --mem="${REPLAY_MEM:-32G}" --time="${REPLAY_TIME:-04:00:00}" \
  --export=ALL,CT_DIR="$CT_DIR",REPLAY_ROOT="$REPLAY_ROOT",DATASETS="$DATASETS",MEMO_REPORTS="${MEMO_REPORTS:-}" \
  -o "$REPLAY_ROOT/logs/replay_%A_%a.out" -e "$REPLAY_ROOT/logs/replay_%A_%a.err" \
  "$CT_DIR/norm42_train_10pct/replay_control/submit_replay_sampling.slurm")
echo "replay=$SAMPLE"
AFTEROK="$SAMPLE" EXT_ROOT="$REPLAY_ROOT" \
  bash "$CT_DIR/norm42_train_10pct/occupancy_extension/queue_reuse_downstream.sh"
