#!/bin/bash
#SBATCH --job-name=count10_exact_prep
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail

: "${CT_DIR:?}"; : "${DATASETS:?}"; : "${EXACT_ROOT:?}"
module load miniforge3/25.3.0-3-a6hh
eval "$(conda shell.bash hook)"
conda activate count-hdf
export PYTHONNOUSERSITE=1
python "$CT_DIR/norm42_train_10pct/exact_training_rows/prepare.py" \
  --datasets "$DATASETS" --output "$EXACT_ROOT/prepared"
