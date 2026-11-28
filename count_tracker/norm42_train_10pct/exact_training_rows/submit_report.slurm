#!/bin/bash
#SBATCH --job-name=count10_exact_report
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -euo pipefail

: "${CT_DIR:?}"; : "${EXACT_ROOT:?}"
module load miniforge3/25.3.0-3-a6hh
eval "$(conda shell.bash hook)"
conda activate count-hdf
export PYTHONNOUSERSITE=1
python "$CT_DIR/norm42_train_10pct/exact_training_rows/report.py" \
  --root "$EXACT_ROOT" --output "$EXACT_ROOT/report.json" | tee "$EXACT_ROOT/report.txt"
