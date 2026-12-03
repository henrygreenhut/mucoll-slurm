#!/usr/bin/env bash
# Single-hit distributions against the same events' SIM, one collection per task.
#SBATCH --job-name=pileup_distributions
#SBATCH --partition=batch
#SBATCH --array=0-5
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
set -euo pipefail
: "${CT_DIR:?}"; : "${PILEUP_ROOT:?}"
collections=(VBC VEC ITBC ITEC OTBC OTEC)
collection=${collections[$SLURM_ARRAY_TASK_ID]}
module load miniforge3/25.3.0-3-a6hh
eval "$(conda shell.bash hook)"
conda activate genbib
export PYTHONNOUSERSITE=1
python "$CT_DIR/norm42_train_10pct/hit_pileup/hit_distributions.py" \
  --spec "$PILEUP_ROOT/spec_proximity.json" --collection "$collection" \
  --output "$PILEUP_ROOT/distributions/$collection.json"
