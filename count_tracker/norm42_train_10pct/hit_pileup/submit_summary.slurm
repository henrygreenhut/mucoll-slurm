#!/usr/bin/env bash
#SBATCH --job-name=pileup_summary
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
: "${CT_DIR:?}"; : "${PILEUP_ROOT:?}"
module load miniforge3/25.3.0-3-a6hh
eval "$(conda shell.bash hook)"
conda activate count-hdf
python "$CT_DIR/norm42_train_10pct/hit_pileup/summarize.py" \
  --proximity-dir "$PILEUP_ROOT/proximity" --track-dir "$PILEUP_ROOT/tracks" \
  --output-dir "$PILEUP_ROOT"
