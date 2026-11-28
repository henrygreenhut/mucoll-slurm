#!/usr/bin/env bash
# One training-pool replay task per plan event.
#SBATCH --job-name=count10_replay
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -euo pipefail

: "${CT_DIR:?}"; : "${REPLAY_ROOT:?}"; : "${DATASETS:?}"
INDEX="${SLURM_ARRAY_TASK_ID:?}"; PLAN="$REPLAY_ROOT/plan.json"
resolve() { python3 "$CT_DIR/norm42_train_10pct/occupancy_extension/plan_task.py" --plan "$PLAN" --stage event --index "$INDEX" --field "$1"; }
TAG="$(resolve tag)"; EVENT_ID="$(resolve event_id)"; SPLIT="$(resolve split)"
MODE="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["mode"])' "$PLAN")"
SEED="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["seed"])' "$PLAN")"
POINT="$REPLAY_ROOT/$TAG"

module load miniforge3/25.3.0-3-a6hh
eval "$(conda shell.bash hook)"
conda activate genbib
export PYTHONNOUSERSITE=1

ARGS=(--datasets "$DATASETS" --conditions "$POINT/conditions" --split "$SPLIT"
      --event-id "$EVENT_ID" --mode "$MODE" --seed "$SEED"
      --output "$POINT/count_samples")
if [ "$MODE" = jitter ]; then
  : "${MEMO_REPORTS:?jitter mode needs MEMO_REPORTS}"
  ARGS+=(--memorization-reports "$MEMO_REPORTS")
fi
python "$CT_DIR/norm42_train_10pct/replay_control/replay_sampler.py" "${ARGS[@]}"
