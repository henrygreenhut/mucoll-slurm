#!/usr/bin/env bash
# List the existing samples and reconstructions for the pile-up study.
#SBATCH --job-name=pileup_spec
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
: "${CT_DIR:?}"; : "${PILEUP_ROOT:?}"
CMP_ROOT="${CMP_ROOT:-/oscar/scratch/$USER/mucoll/count_tracker_cmp}"
mkdir -p "$PILEUP_ROOT"
python3 "$CT_DIR/norm42_train_10pct/hit_pileup/spec.py" --cmp-root "$CMP_ROOT" \
  --proximity "$PILEUP_ROOT/spec_proximity.json" --tracks "$PILEUP_ROOT/spec_tracks.json"
