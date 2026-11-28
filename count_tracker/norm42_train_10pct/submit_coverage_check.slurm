#!/usr/bin/env bash
# Training-pool coverage versus occupancy, one collection per array task.
#SBATCH --job-name=count10_coverage
#SBATCH --partition=batch
#SBATCH --array=0-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=12:00:00
set -euo pipefail

: "${CT_DIR:?}"; : "${MEMO_ROOT:?}"
# POINTS: space-separated occupancy points; SIM_DIRS: the matching
# extract_sim_hits.py directories, in the same order.
: "${POINTS:?}"; : "${SIM_DIRS:?}"
STUDY="${STUDY:-/oscar/scratch/$USER/mucoll/count_tracker_cmp/norm42_train_10pct}"
collections=(VBC VEC ITBC ITEC OTBC OTEC)
collection=${collections[$SLURM_ARRAY_TASK_ID]}
read -r -a points <<<"$POINTS"; read -r -a sims <<<"$SIM_DIRS"
(( ${#points[@]} == ${#sims[@]} )) || { echo "POINTS and SIM_DIRS differ in length" >&2; exit 2; }
ARGS=()
for i in "${!points[@]}"; do ARGS+=(--point "${points[$i]}" --sim-hits "${sims[$i]}"); done

module load miniforge3/25.3.0-3-a6hh
eval "$(conda shell.bash hook)"
conda activate genbib
export PYTHONNOUSERSITE=1

python "$CT_DIR/norm42_train_10pct/coverage_check.py" \
  --collection "$collection" --datasets "$STUDY/datasets" "${ARGS[@]}" \
  --workers "${SLURM_CPUS_PER_TASK:-1}" --output "${COVERAGE_OUTPUT:-$MEMO_ROOT/coverage}"
