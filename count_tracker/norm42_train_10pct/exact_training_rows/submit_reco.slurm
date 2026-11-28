#!/bin/bash
#SBATCH --job-name=count10_exact_reco
#SBATCH --partition=batch
#SBATCH --array=0-9%10
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=48:00:00
set -euo pipefail

: "${CT_DIR:?}"; : "${EXACT_ROOT:?}"; : "${IMAGE:?}"; : "${BENCHMARK_DIR:?}"
EVENTS=(train_only train_plus_val); LOWER=(0 30 70 110 150); UPPER=(30 70 110 150 180)
TASK="${SLURM_ARRAY_TASK_ID:?}"; EVENT="${EVENTS[$((TASK / 5))]}"; REGION=$((TASK % 5))
MIN="${LOWER[$REGION]}"; MAX="${UPPER[$REGION]}"; TAG="theta_$(printf '%03d' "$MIN")_$(printf '%03d' "$MAX")"
DIGI_FILE="$EXACT_ROOT/events/$EVENT/theta_split/$TAG/split_output.edm4hep.root"
OUTPUT_DIR="$EXACT_ROOT/events/$EVENT/theta_reco/$TAG"
if [ -f "$OUTPUT_DIR/reco_output.edm4hep.root" ]; then echo "$EVENT/$TAG reco exists"; exit 0; fi
IMAGE="$IMAGE" BENCHMARK_DIR="$BENCHMARK_DIR" DIGI_FILE="$DIGI_FILE" OUTPUT_DIR="$OUTPUT_DIR" NUM_EVENTS=1 \
  bash "$CT_DIR/v3_fullbx/run_reco_v3_theta.sh" --stage reco --split-input
