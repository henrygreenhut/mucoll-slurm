#!/usr/bin/env bash
# Digitization survival and per-track hit usage; task i takes entries
# i, i + TRACK_TASKS, ... of the track spec.
#SBATCH --job-name=pileup_tracks
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
set -euo pipefail
: "${CT_DIR:?}"; : "${PILEUP_ROOT:?}"; : "${TRACK_TASKS:?}"
module load miniforge3/25.3.0-3-a6hh
eval "$(conda shell.bash hook)"
conda activate count-hdf
export PYTHONNOUSERSITE=1
python "$CT_DIR/norm42_train_10pct/hit_pileup/track_hit_usage.py" \
  --spec "$PILEUP_ROOT/spec_tracks.json" --index "${SLURM_ARRAY_TASK_ID:?}" \
  --stride "$TRACK_TASKS" --output-dir "$PILEUP_ROOT/tracks"
