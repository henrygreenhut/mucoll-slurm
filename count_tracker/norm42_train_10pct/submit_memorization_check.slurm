#!/usr/bin/env bash
# Nearest-neighbour memorization check, one collection per array task.
#SBATCH --job-name=count10_memo
#SBATCH --partition=batch
#SBATCH --array=0-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
set -euo pipefail

: "${CT_DIR:?export CT_DIR as the count_tracker directory}"
: "${MEMO_ROOT:?export MEMO_ROOT as the memorization-check output root}"
STUDY="${STUDY:-/oscar/scratch/$USER/mucoll/count_tracker_cmp/norm42_train_10pct}"
EXT="$STUDY/occupancy_extension"
collections=(VBC VEC ITBC ITEC OTBC OTEC)
collection=${collections[$SLURM_ARRAY_TASK_ID]}

module load miniforge3/25.3.0-3-a6hh
eval "$(conda shell.bash hook)"
conda activate genbib
export PYTHONNOUSERSITE=1

# POINTS (space separated) overrides the two fresh 10% cohorts, e.g. with
# the matching replay-control points.
POINTS="${POINTS:-$EXT/priority1_10pct_first5/n0167 $EXT/priority3_10pct_second5/n0167}"
POINT_ARGS=()
for point in $POINTS; do POINT_ARGS+=(--point "$point"); done

python "$CT_DIR/norm42_train_10pct/memorization_check.py" \
  --collection "$collection" \
  --datasets "$STUDY/datasets" \
  "${POINT_ARGS[@]}" \
  --sim-hits "$MEMO_ROOT/sim_hits" \
  --workers "${SLURM_CPUS_PER_TASK:-1}" \
  --output "${MEMO_OUTPUT:-$MEMO_ROOT/reports}"
