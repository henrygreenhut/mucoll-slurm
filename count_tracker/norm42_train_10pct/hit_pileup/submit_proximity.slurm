#!/usr/bin/env bash
# Same-sensor hit proximity, one collection per array task.
#SBATCH --job-name=pileup_proximity
#SBATCH --partition=batch
#SBATCH --array=0-5
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=12:00:00
set -euo pipefail
: "${CT_DIR:?}"; : "${PILEUP_ROOT:?}"
collections=(VBC VEC ITBC ITEC OTBC OTEC)
collection=${collections[$SLURM_ARRAY_TASK_ID]}
module load miniforge3/25.3.0-3-a6hh
eval "$(conda shell.bash hook)"
conda activate genbib
export PYTHONNOUSERSITE=1
python "$CT_DIR/norm42_train_10pct/hit_pileup/hit_proximity.py" \
  --spec "$PILEUP_ROOT/spec_proximity.json" --collection "$collection" \
  --workers "${SLURM_CPUS_PER_TASK:-1}" --output "$PILEUP_ROOT/proximity/$collection.json"
