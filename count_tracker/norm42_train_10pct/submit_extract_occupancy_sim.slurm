#!/usr/bin/env bash
# Extract the SIM hits of every event of one occupancy point per array task.
# Event IDs repeat across points, so each point gets its own directory.
#SBATCH --job-name=count10_occ_simhits
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
set -euo pipefail

: "${CT_DIR:?}"; : "${MEMO_ROOT:?}"; : "${POINTS:?space-separated occupancy points}"
read -r -a points <<<"$POINTS"
point="${points[$SLURM_ARRAY_TASK_ID]}"
label="$(basename "$(dirname "$point")")__$(basename "$point")"

module load miniforge3/25.3.0-3-a6hh
eval "$(conda shell.bash hook)"
conda activate count-hdf
export PYTHONNOUSERSITE=1

python "$CT_DIR/norm42_train_10pct/extract_sim_hits.py" \
  --point "$point" --output "$MEMO_ROOT/sim_hits_by_point/$label"
