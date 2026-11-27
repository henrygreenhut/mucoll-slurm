#!/usr/bin/env bash
# Extract the SIM hits of the fresh 10% evaluation events from ROOT.
#SBATCH --job-name=count10_simhits
#SBATCH --partition=batch
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
set -euo pipefail

: "${CT_DIR:?export CT_DIR as the count_tracker directory}"
: "${MEMO_ROOT:?export MEMO_ROOT as the memorization-check output root}"
EXT="${EXT:-/oscar/scratch/$USER/mucoll/count_tracker_cmp/norm42_train_10pct/occupancy_extension}"

module load miniforge3/25.3.0-3-a6hh
eval "$(conda shell.bash hook)"
conda activate count-hdf
export PYTHONNOUSERSITE=1

python "$CT_DIR/norm42_train_10pct/extract_sim_hits.py" \
  --point "$EXT/priority1_10pct_first5/n0167" \
  --point "$EXT/priority3_10pct_second5/n0167" \
  --output "$MEMO_ROOT/sim_hits"
