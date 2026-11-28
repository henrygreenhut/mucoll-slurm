#!/bin/bash
#SBATCH --job-name=count10_exact_digi
#SBATCH --partition=batch
#SBATCH --array=0-1%2
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=12:00:00
set -euo pipefail

: "${CT_DIR:?}"; : "${EXACT_ROOT:?}"; : "${IMAGE:?}"; : "${BENCHMARK_DIR:?}"
EVENTS=(train_only train_plus_val); EVENT="${EVENTS[${SLURM_ARRAY_TASK_ID:?}]}"
INPUT_FILE="$EXACT_ROOT/inputs/$EVENT/input.edm4hep.root"
OUTPUT_DIR="$EXACT_ROOT/digi/$EVENT/digi"
if [ -f "$OUTPUT_DIR/digi_output.edm4hep.root" ]; then echo "$EVENT digi exists"; exit 0; fi
IMAGE="$IMAGE" BENCHMARK_DIR="$BENCHMARK_DIR" INPUT_FILE="$INPUT_FILE" \
  OUTPUT_DIR="$OUTPUT_DIR" NUM_EVENTS=1 \
  bash "$CT_DIR/v3_fullbx/run_reco_v3_theta.sh" --stage digi
